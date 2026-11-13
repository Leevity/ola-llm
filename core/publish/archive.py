"""把导出产物 + manifest + README 打成一个 zip。"""

from __future__ import annotations

import json
import zipfile
from pathlib import Path

from .. import paths
from ..spec import RunSpec, TaskSpec, sha256_file
from .manifest import build_manifest, model_name

README = """# {name}

由 MiniMind Studio 导出（run `{run_id}`）。

- 底座：{base}（{fmt}）
- 任务：{task} / {kind}
- 训练：{rows} 条 × {epochs} epoch，max_seq_len={seq}
- 评测：intent_accuracy={acc}，param_exact={param}，parse_failure={parse}

## 文件

```
{listing}
```

## 推荐推理参数

temperature={temp}，top_p={top_p}，top_k={top_k}，max_new_tokens={max_new}
"""


def _listing(manifest: dict) -> str:
    return "\n".join(f"{item['path']}  ({item['bytes']} bytes)" for item in manifest.get("files", []))


def build_archive(run: RunSpec, task: TaskSpec, *, version: str | None = None) -> dict:
    manifest = build_manifest(run, task, version=version)
    name = manifest["name"]
    version_text = manifest["version"]
    target = paths.dist_dir() / f"{name}-{version_text}.zip"
    target.parent.mkdir(parents=True, exist_ok=True)

    overall = manifest.get("eval") or {}
    runtime = manifest.get("recommended_runtime") or {}
    readme = README.format(
        name=name,
        run_id=run.run_id,
        base=manifest["base"]["model"],
        fmt=manifest["base"]["format"],
        task=manifest["task"]["id"],
        kind=manifest["task"]["kind"],
        rows=manifest["training"]["rows"],
        epochs=manifest["training"]["epochs"],
        seq=manifest["training"]["max_seq_len"],
        acc=overall.get("intent_accuracy", "-"),
        param=overall.get("param_exact", "-"),
        parse=overall.get("parse_failure", "-"),
        listing=_listing(manifest),
        temp=runtime.get("temperature", 0.3),
        top_p=runtime.get("top_p", 0.95),
        top_k=runtime.get("top_k", 50),
        max_new=runtime.get("max_new_tokens", 60),
    )

    with zipfile.ZipFile(target, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        zf.writestr("manifest.json", json.dumps(manifest, ensure_ascii=False, indent=2))
        zf.writestr("README.md", readme)
        for item in manifest.get("files", []):
            src = run.dir() / item["path"]
            if src.exists():
                zf.write(src, item["path"])

    return {
        "path": str(target),
        "name": name,
        "version": version_text,
        "bytes": target.stat().st_size,
        "sha256": sha256_file(target),
        "files": len(manifest.get("files", [])),
        "manifest": manifest,
    }
