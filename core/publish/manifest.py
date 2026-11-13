"""发布包 manifest：把 run 的配置、指标、产物清单固化成一份可校验的 JSON。"""

from __future__ import annotations

import json
import re
from pathlib import Path

from ..spec import RunSpec, TaskSpec, now_iso, sha256_file, sha256_text
from ..engines.convert.export import collect_files

SCHEMA = "minimind-studio.model/1"
FORBIDDEN_NAMES = {"console.log", "events.jsonl", "run.yaml", ".env", "eval_raw.jsonl", "resume.pth"}
# Windows 盘符（两种斜杠）、UNC 路径、POSIX 家目录/系统目录。
# 不能写成 ``[A-Za-z]:[\\/]`` 就完事 —— 单字符盘符后面必须跟分隔符，
# 否则 ``http://x`` 里的 ``p:/`` 会被误判成绝对路径。
ABS_PATH_RE = re.compile(
    r"(?<![\w])(?:[A-Za-z]:[\\/](?=[^\s\"'])|\\\\[A-Za-z0-9_.\-]+\\|/(?:home|Users|root|mnt|opt|srv|var|tmp)/)"
)


def model_name(run: RunSpec, task: TaskSpec) -> str:
    engine = run.engine.name.replace("_", "")
    return f"{run.task_id}-{run.base.name}-{engine}-lora"


def build_manifest(run: RunSpec, task: TaskSpec, *, version: str | None = None) -> dict:
    files = collect_files(run)
    if not files:
        files = _fallback_files(run)

    report = None
    eval_path = run.dir() / "eval.json"
    if eval_path.exists():
        report = json.loads(eval_path.read_text(encoding="utf-8"))

    chat_template_sha = ""
    tokenizer_dir = run.base.tokenizer_path
    if tokenizer_dir:
        for name in ("chat_template.jinja",):
            path = Path(tokenizer_dir) / name
            if path.exists():
                chat_template_sha = sha256_file(path)

    tools_sha = task.tools_sha256() if task.exists_tools() else ""

    return {
        "schema": SCHEMA,
        "name": model_name(run, task),
        "version": version or f"{task.version}.0.0",
        "run_id": run.run_id,
        "task": {"id": task.id, "name": task.name or task.id, "kind": task.kind},
        "base": {"model": run.base.name, "sha256": run.base.sha256, "format": run.base.format},
        "engine": run.engine.model_dump(mode="json"),
        "training": {
            "rows": run.dataset.rows,
            "epochs": run.hyperparams.epochs,
            "batch_size": run.hyperparams.batch_size,
            "learning_rate": run.hyperparams.learning_rate,
            "max_seq_len": run.hyperparams.max_seq_len,
            "lora_rank": run.hyperparams.lora_rank,
            "dataset_sha256": run.dataset.sha256,
        },
        "eval": (report or {}).get("overall", {}),
        "gate": (report or {}).get("gate", {}),
        "holdout_gate": (report or {}).get("holdout_gate", {}),
        "release_gate": (report or {}).get("release_gate", {}),
        "evaluated_segments": (report or {}).get("evaluated_segments", []),
        "split_version": (report or {}).get("split_version", 0),
        "files": files,
        "recommended_runtime": run.eval.model_dump(mode="json"),
        "chat_template_sha256": chat_template_sha,
        "tools_sha256": tools_sha,
        "created_at": now_iso(),
    }


def _fallback_files(run: RunSpec) -> list[dict]:
    """还没导出时，把 LoRA 权重直接列进 manifest，保证有东西可发。"""
    candidates = ["lora.pth", "adapter_model.safetensors", "adapter/adapter_model.safetensors"]
    out: list[dict] = []
    for rel in candidates:
        path = run.dir() / rel
        if path.exists():
            out.append({"path": rel, "bytes": path.stat().st_size, "sha256": sha256_file(path)})
    return out


def write_manifest(run: RunSpec, task: TaskSpec, target: Path | None = None, **kwargs) -> Path:
    path = target or (run.dir() / "exports" / "manifest.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = build_manifest(run, task, **kwargs)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def verify_manifest(manifest: dict, root: Path) -> list[str]:
    """校验清单：文件存在、sha256 匹配、无敏感文件、无绝对路径。返回问题列表。"""
    problems: list[str] = []
    files = manifest.get("files") or []
    if not files:
        problems.append("manifest 里没有任何文件")

    for item in files:
        rel = item.get("path", "")
        name = Path(rel).name
        if name in FORBIDDEN_NAMES or "review/" in rel.replace("\\", "/"):
            problems.append(f"禁止发布的文件: {rel}")
            continue
        path = root / rel
        if not path.exists():
            problems.append(f"文件不存在: {rel}")
            continue
        if item.get("sha256") and sha256_file(path) != item["sha256"]:
            problems.append(f"sha256 不匹配: {rel}")
        if path.suffix.lower() in {".txt", ".md", ".json", ".yaml", ".yml", ".py"} and path.stat().st_size < 2_000_000:
            text = path.read_text(encoding="utf-8", errors="replace")
            if ABS_PATH_RE.search(text):
                problems.append(f"含绝对路径: {rel}")

    if not manifest.get("tools_sha256"):
        problems.append("manifest 缺少 tools_sha256（工具表是契约，必须记录）")
    if not manifest.get("base", {}).get("sha256"):
        problems.append("manifest 缺少底座 sha256")
    return problems


def manifest_sha(manifest: dict) -> str:
    return sha256_text(json.dumps(manifest, ensure_ascii=False, sort_keys=True))
