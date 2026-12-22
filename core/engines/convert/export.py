"""导出：服务侧只拼命令与读状态，重活都在 ``export_runner.py`` 子进程里。"""

from __future__ import annotations

import os
from pathlib import Path

from ... import paths
from ...config import StudioConfig
from ...spec import RunSpec, sha256_file

FORMATS = ("lora", "merged", "gguf", "ollama")
FORMAT_LABELS = {
    "lora": "LoRA 权重",
    "merged": "合并 safetensors",
    "gguf": "GGUF",
    "ollama": "Ollama Modelfile",
}


def hf_base_dir(run: RunSpec, config: StudioConfig) -> Path | None:
    """合并导出必须落成标准 transformers 目录，所以要有一份 HF 架构的底座。

    原生 ``.pth`` 的 run 里 ``base.tokenizer_path`` 指向 minimind 的 ``model/``（只有 tokenizer，
    没有 config.json），不能直接当 HF 底座用；优先取底座登记目录，其次 config 的默认目录。
    """
    candidates = [
        run.base.tokenizer_path,
        os.environ.get("MINIMIND_STUDIO_HF_BASE"),
        str(config.minimind_model_dir),
        str(paths.REPO_ROOT.parent / "models" / "minimind-3"),
        str(paths.expand_home("~/models/minimind-3")),
    ]
    for value in candidates:
        if not value:
            continue
        path = paths.expand_home(value)
        if (path / "config.json").exists():
            return path
    return None


def export_cmd(
    run: RunSpec,
    config: StudioConfig,
    formats: list[str],
    *,
    quant_types: list[str] | None = None,
) -> dict:
    argv = [
        config.python_exe(),
        "-m",
        "core.engines.convert.export_runner",
        "--run-dir",
        str(run.dir()),
        "--formats",
        ",".join(formats),
    ]
    env = dict(os.environ)
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONUNBUFFERED"] = "1"
    env["MINIMIND_STUDIO_HOME"] = str(paths.home())
    env["MINIMIND_STUDIO_REPO"] = str(config.repo_path())
    hf_base = hf_base_dir(run, config)
    if hf_base:
        env["MINIMIND_STUDIO_HF_BASE"] = str(hf_base)
    if quant_types:
        env["MINIMIND_STUDIO_LLAMA_QUANT_TYPES"] = ",".join(
            t.strip().upper() for t in quant_types if t.strip()
        )
    llama_root = config.llama_cpp_root()
    if llama_root:
        # 子进程不在服务进程里读 config，必须显式把探测结果带过去
        env["MINIMIND_STUDIO_LLAMA_CPP"] = str(llama_root)
        env["MINIMIND_STUDIO_LLAMA_CPP_PYTHONPATH"] = str(llama_root / "gguf-py")
        quantize = config.llama_quantize_bin()
        if quantize:
            env["MINIMIND_STUDIO_LLAMA_QUANTIZE"] = str(quantize)
    return {"argv": argv, "cwd": str(paths.REPO_ROOT), "env": env}


def run_export(
    run: RunSpec,
    config: StudioConfig,
    formats: list[str],
    *,
    quant_types: list[str] | None = None,
    on_event=None,
    on_log=None,
) -> dict:
    """同步跑一次导出（引擎 ``export()`` 与测试用；服务端走 ``export_cmd`` + 作业线程）。"""
    from ...services import ProcessRunner

    cmd = export_cmd(run, config, formats, quant_types=quant_types)
    result = ProcessRunner().run(
        cmd["argv"], cwd=cmd["cwd"], env=cmd["env"], on_event=on_event, on_log=on_log
    )
    return {
        "returncode": result.code,
        "error": result.error,
        "status": read_status(run)["formats"],
    }


def read_status(run: RunSpec) -> dict:
    import json

    path = run.dir() / "exports" / "status.json"
    if not path.exists():
        return {"formats": {}}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return {"formats": {}}


def availability(run: RunSpec, config: StudioConfig) -> list[dict]:
    """每种格式当前是否可用，以及不可用的原因。"""
    status = read_status(run)["formats"]
    llama = config.llama_cpp_convert_script()
    gguf_done = status.get("gguf", {}).get("state") == "done"
    has_lora = (run.dir() / "lora.pth").exists() or (run.dir() / "adapter").exists()
    hf_base = hf_base_dir(run, config)
    items = []
    for fmt in FORMATS:
        available = True
        reason = None
        if fmt in ("lora", "merged") and not has_lora:
            available, reason = False, "训练尚未产出 LoRA 权重"
        if fmt == "merged" and available and not hf_base:
            available, reason = False, "找不到 transformers 底座目录（需要 config.json）"
        if fmt == "gguf" and not llama:
            available, reason = False, (
                "未找到 llama.cpp 的 convert_hf_to_gguf.py：运行 python tools/setup_llama_cpp.py "
                "自动准备，或在 config.yaml 配置 llama_cpp_dir / 设置 MINIMIND_STUDIO_LLAMA_CPP"
            )
        if fmt == "ollama" and not gguf_done:
            available, reason = False, "需要先生成 GGUF（同上，准备 llama.cpp 后重试）"
        entry = status.get(fmt, {})
        size = entry.get("bytes") if isinstance(entry, dict) else None
        items.append(
            {
                "format": fmt,
                "label": FORMAT_LABELS[fmt],
                "available": available,
                "reason": reason,
                "state": entry.get("state", "idle") if isinstance(entry, dict) else "idle",
                "bytes": size,
                "files": entry.get("files", []) if isinstance(entry, dict) else [],
                "error": entry.get("error") if isinstance(entry, dict) else None,
                "updatedAt": entry.get("updated_at") if isinstance(entry, dict) else None,
            }
        )
    return items


def collect_files(run: RunSpec) -> list[dict]:
    """导出产物的清单（发布前校验用）。"""
    out: list[dict] = []
    folder = run.dir() / "exports"
    if not folder.exists():
        return out
    skip = {"status.json", "manifest.json"}  # manifest 自己引用自己会造成 sha 循环
    for path in sorted(folder.rglob("*")):
        if not path.is_file() or path.name in skip:
            continue
        rel = path.relative_to(run.dir()).as_posix()
        out.append(
            {
                "path": rel,
                "bytes": path.stat().st_size,
                "sha256": sha256_file(path),
            }
        )
    return out
