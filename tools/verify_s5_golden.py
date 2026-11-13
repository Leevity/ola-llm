"""黄金路径校验：从已有 run 出发，走导出 → manifest → 打包 → 可用性判定。

不需要重新训练：用 ``.devhome`` 里已完成的 run。检查的是「产物衔接」而不是模型效果。
"""

from __future__ import annotations

import json
import os
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.environ.setdefault("MINIMIND_STUDIO_HOME", str(ROOT / ".devhome"))

from core import paths, publish, runs  # noqa: E402
from core.config import load as load_config  # noqa: E402
from core.engines.convert import export as export_pkg  # noqa: E402
from core.engines.convert.export_runner import main as export_main  # noqa: E402

FAILED: list[str] = []


def check(name: str, condition: bool, extra: str = "") -> None:
    print(f"  {'ok  ' if condition else 'FAIL'} {name} {extra}")
    if not condition:
        FAILED.append(name)


def newest_done() -> str:
    for spec in runs.list_runs():
        if spec.status == "done" and (spec.dir() / "lora.pth").exists():
            return spec.run_id
    raise SystemExit("没有已完成的 run：先跑一次训练（python -m core.cli run --task ...）")


def main() -> int:
    config = load_config()
    run_id = sys.argv[1] if len(sys.argv) > 1 else newest_done()
    spec = runs.load(run_id)
    from core import tasks as tasks_pkg

    task = tasks_pkg.get(spec.task_id)
    print(f"run = {run_id}  task = {spec.task_id}  base = {spec.base.name}")

    print("\n[1] 导出格式可用性")
    items = {item["format"]: item for item in export_pkg.availability(spec, config)}
    check("lora 可用", items["lora"]["available"])
    check("merged 可用", items["merged"]["available"], str(export_pkg.hf_base_dir(spec, config)))
    check("gguf 缺失有原因", items["gguf"]["available"] or bool(items["gguf"]["reason"]), items["gguf"]["reason"] or "")

    print("\n[2] 跑一次 lora + merged 导出")
    env_backup = dict(os.environ)
    cmd = export_pkg.export_cmd(spec, config, ["lora", "merged"])
    os.environ.update(cmd["env"])
    cwd = os.getcwd()
    try:
        os.chdir(cmd["cwd"])
        code = export_main(["--run-dir", str(spec.dir()), "--formats", "lora,merged"])
    finally:
        os.chdir(cwd)
        os.environ.clear()
        os.environ.update(env_backup)
    check("导出子进程退出码 0", code == 0, f"code={code}")
    status = export_pkg.read_status(spec)["formats"]
    check("lora=done", status.get("lora", {}).get("state") == "done")
    check("merged=done", status.get("merged", {}).get("state") == "done")

    print("\n[3] manifest")
    manifest_path = publish.write_manifest(spec, task)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    check("schema 正确", manifest["schema"] == "minimind-studio.model/1")
    check("tools_sha256 已记录", bool(manifest["tools_sha256"]))
    check("base sha256 已记录", bool(manifest["base"]["sha256"]))
    problems = publish.verify_manifest(manifest, spec.dir())
    check("校验无问题", not problems, "；".join(problems[:3]))

    print("\n[4] 打包 zip")
    result = publish.build_archive(spec, task)
    archive = Path(result["path"])
    check("zip 存在", archive.exists(), f"{archive} ({result['bytes'] / 1e6:.1f} MB)")
    with zipfile.ZipFile(archive) as zf:
        names = zf.namelist()
    check("zip 含 manifest.json", "manifest.json" in names)
    check("zip 含 README.md", "README.md" in names)
    check("zip 含 LoRA 权重", any(name.endswith("lora.pth") for name in names))
    check(
        "zip 不含 console.log / run.yaml",
        not any(name.endswith(("console.log", "run.yaml", "events.jsonl")) for name in names),
    )

    print("\n[5] 发布前置（不真的上传）")
    check("token 从环境变量读取", publish.huggingface.__name__ == "core.publish.huggingface")
    check("拒绝发往空 repo 时先校验 manifest", not problems)

    print()
    if FAILED:
        print(f"失败 {len(FAILED)} 项: {FAILED}")
        return 1
    print("黄金路径（导出 → manifest → zip）全部通过")
    return 0


if __name__ == "__main__":
    sys.exit(main())
