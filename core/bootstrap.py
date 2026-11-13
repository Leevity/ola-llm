"""把历史数据（``dataset/sft_router.jsonl``）导入成任务模板与任务数据集。

这是「迁移」入口，不属于训练主链路：读一次旧 jsonl，抽出 system prompt / tools /
catalog，建任务、导数据集，可选把旧 LoRA 登记成历史 run。
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

from . import models, paths, tasks as tasks_pkg
from .build import import_jsonl, rebuild_catalog_from_dataset
from .build.review import dataset_rows
from .data import normalize_row, read_jsonl
from .runs import artifacts, create as create_run, write_health, write_eval
from .spec import BaseRef, DatasetRef, HyperParams, RunSpec, TaskSpec, now_iso, sha256_file
from .tokens import TokenizerAdapter

DEFAULT_TASK_ID = "ola-intent-router"
TEMPLATE_ID = "tool-call-router"


def extract_template(jsonl: Path) -> tuple[str, list[dict]]:
    rows = read_jsonl(jsonl)
    if not rows:
        raise ValueError(f"{jsonl} 为空")
    conv = rows[0]["conversations"]
    system = next((m for m in conv if m.get("role") == "system"), None)
    if not system:
        raise ValueError("数据里没有 system 消息")
    tools = system.get("tools")
    if isinstance(tools, str):
        tools = json.loads(tools)
    if not isinstance(tools, list) or not tools:
        raise ValueError("system 消息里没有 tools")
    return system.get("content", ""), tools


def write_template(system_prompt: str, tools: list[dict], overwrite: bool = False) -> Path:
    folder = paths.TEMPLATES_DIR / TEMPLATE_ID
    folder.mkdir(parents=True, exist_ok=True)
    system_path = folder / "system.txt"
    tools_path = folder / "tools.json"
    if overwrite or not system_path.exists():
        system_path.write_text(system_prompt.strip() + "\n", encoding="utf-8")
    if overwrite or not tools_path.exists():
        tools_path.write_text(json.dumps(tools, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return folder


def import_legacy(
    jsonl: str | Path,
    *,
    task_id: str = DEFAULT_TASK_ID,
    tokenizer_dir: str | Path | None = None,
    legacy_lora: str | Path | None = None,
    overwrite_template: bool = False,
) -> dict:
    jsonl = Path(jsonl)
    system_prompt, tools = extract_template(jsonl)
    template_dir = write_template(system_prompt, tools, overwrite=overwrite_template)

    tokenizer_path = Path(tokenizer_dir) if tokenizer_dir else None
    if tokenizer_path is None:
        # 不再写死 D:\llm：优先用 config 的底座目录，再探测同级 / 家目录
        from .config import load as load_config

        config = load_config()
        for candidate in (
            Path(config.minimind_model_dir),
            paths.REPO_ROOT.parent / "models" / "minimind-3",
            paths.expand_home("~/models/minimind-3"),
        ):
            if (candidate / "tokenizer.json").exists():
                tokenizer_path = candidate
                break
    if tokenizer_path is None:
        raise FileNotFoundError("需要 tokenizer 目录（传 tokenizer_dir 或配置 minimind_repo）")
    tokenizer = TokenizerAdapter.from_dir(tokenizer_path)

    payload = {
        "id": task_id,
        "name": "Ola 意图路由（导入）",
        "kind": "tool_call_router",
        "base": "minimind-3",
        "system_prompt_file": "system.txt",
        "tools_file": "tools.json",
        "catalog_file": "catalog.md",
    }
    task = tasks_pkg.create(payload)
    imported = import_jsonl(task, jsonl, tokenizer_path)
    rebuild_catalog_from_dataset(task, limit_per_intent=12)

    result = {"taskId": task.id, "template": str(template_dir), "import": imported}

    if legacy_lora and Path(legacy_lora).exists():
        lora_path = Path(legacy_lora)
        from .config import load as load_config

        default_pth = load_config().minimind_out_dir / "full_sft_768.pth"
        base = BaseRef(
            name=default_pth.stem,
            path=str(default_pth),
            sha256=sha256_file(default_pth) if default_pth.exists() else None,
            format="minimind_pth",
            hidden_size=768,
            num_hidden_layers=8,
            tokenizer_path=str(tokenizer_path),
        )
        existing = [r for r in __import__("core.runs", fromlist=["list_runs"]).list_runs() if r.run_id == "legacy-router"]
        if existing:
            result["legacyRun"] = "legacy-router（已存在）"
        else:
            spec = RunSpec(
                run_id="legacy-router",
                task_id=task.id,
                status="done",
                fingerprint="",
                base=base,
                engine={"name": "minimind", "version": "0.1.0"},
                dataset=DatasetRef(
                    file="dataset.jsonl",
                    sha256=sha256_file(jsonl),
                    rows=len(read_jsonl(jsonl)),
                    intents={},
                    source="jsonl",
                ),
                hyperparams=HyperParams(epochs=30, batch_size=8, max_seq_len=2700),
            )
            folder = paths.run_dir(spec.run_id)
            folder.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(jsonl, folder / "dataset.jsonl")
            shutil.copyfile(lora_path, folder / "lora.pth")
            (folder / "console.log").write_text("legacy import\n", encoding="utf-8")
            spec.artifacts = [a["path"] for a in artifacts(spec.run_id)]
            spec.save()
            result["legacyRun"] = spec.run_id
    return result
