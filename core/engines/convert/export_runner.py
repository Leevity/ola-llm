"""导出子进程：LoRA / 合并 safetensors / GGUF / Ollama Modelfile。

放在子进程里是因为合并要加载完整权重；导出失败不能把服务进程拖下水。
每种格式都在 ``exports/<fmt>/`` 下有独立目录，状态写进 ``exports/status.json``。
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

RUN_DIR = None
EVENT_OUT = None
FORMATS = ("lora", "merged", "gguf", "ollama")


def emit(obj: dict) -> None:
    EVENT_OUT.write(json.dumps(obj, ensure_ascii=False) + "\n")
    EVENT_OUT.flush()


def _isolate_stdout() -> None:
    global EVENT_OUT
    if EVENT_OUT is not None:
        return
    EVENT_OUT = os.fdopen(os.dup(1), "w", encoding="utf-8", buffering=1)
    os.dup2(2, 1)
    sys.stdout = sys.stderr


def _read_run() -> dict:
    import yaml

    return yaml.safe_load(open(os.path.join(RUN_DIR, "run.yaml"), encoding="utf-8"))


def _status_path() -> str:
    return os.path.join(RUN_DIR, "exports", "status.json")


def _load_status() -> dict:
    path = _status_path()
    if not os.path.exists(path):
        return {"formats": {}}
    try:
        return json.loads(open(path, encoding="utf-8").read())
    except json.JSONDecodeError:
        return {"formats": {}}


def _save_status(status: dict) -> None:
    os.makedirs(os.path.dirname(_status_path()), exist_ok=True)
    tmp = _status_path() + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(status, fh, ensure_ascii=False, indent=2)
    os.replace(tmp, _status_path())


def _mark(fmt: str, state: str, **extra) -> None:
    status = _load_status()
    entry = status.setdefault("formats", {}).setdefault(fmt, {})
    entry.update({"state": state, "updated_at": time.strftime("%Y-%m-%dT%H:%M:%S"), **extra})
    if state == "done":
        entry.pop("error", None)  # 上一次失败的错误不该留在成功记录里
    _save_status(status)


def _dir_size(path: str) -> int:
    if os.path.isfile(path):
        return os.path.getsize(path)
    total = 0
    for root, _dirs, files in os.walk(path):
        for name in files:
            total += os.path.getsize(os.path.join(root, name))
    return total


def _files(path: str) -> list[str]:
    if os.path.isfile(path):
        return [path]
    out: list[str] = []
    for root, _dirs, names in os.walk(path):
        for name in names:
            out.append(os.path.join(root, name))
    return out


# --------------------------------------------------------------------------- #
# LoRA
# --------------------------------------------------------------------------- #
def export_lora(run: dict) -> list[str]:
    out = os.path.join(RUN_DIR, "exports", "lora")
    os.makedirs(out, exist_ok=True)
    engine = run["engine"]["name"]
    if engine == "minimind":
        src = os.path.join(RUN_DIR, "lora.pth")
        if not os.path.exists(src):
            raise FileNotFoundError("缺少 lora.pth")
        shutil.copyfile(src, os.path.join(out, "lora.pth"))
        return [os.path.join(out, "lora.pth")]
    adapter = os.path.join(RUN_DIR, "adapter")
    if not os.path.isdir(adapter):
        raise FileNotFoundError("缺少 adapter 目录")
    target = os.path.join(out, "adapter")
    shutil.copytree(adapter, target, dirs_exist_ok=True)
    return _files(target)


# --------------------------------------------------------------------------- #
# 合并
# --------------------------------------------------------------------------- #
def _export_home(value: str) -> str:
    """run.yaml 里允许 ``~/`` 表示 Studio HOME，不能交给 os.path.expanduser。"""
    from core.paths import expand_home

    return str(expand_home(value))


def _hf_export_dir(run: dict) -> str | None:
    override = os.environ.get("MINIMIND_STUDIO_HF_BASE") or ""
    if override and os.path.exists(os.path.join(_export_home(override), "config.json")):
        return _export_home(override)
    tokenizer_path = run["base"].get("tokenizer_path")
    if tokenizer_path and os.path.exists(os.path.join(_export_home(tokenizer_path), "config.json")):
        return _export_home(tokenizer_path)
    return None


def _tokenizer_dir(run: dict, hf_dir: str) -> str:
    """导出用的 tokenizer 目录：优先取「与底座权重配对」的那份。

    ``_hf_export_dir`` 返回的是「HF 架构模板目录」，只用来建模型结构。仓库里有两份
    minimind tokenizer（上游 ``model/tokenizer.json`` 482KB 与 HF 版 451KB，词表
    逐 id 相同、真实文本编码逐条相同，只有 JSON 序列化格式不同），所以这里不追求
    「文件一致」，只保证取到训练时登记的那份；万一底座目录将来真的换了词表，
    下面的回读校验会拦下来。
    """
    override = os.environ.get("MINIMIND_STUDIO_EXPORT_TOKENIZER") or ""
    candidates = [override, run["base"].get("tokenizer_path"), hf_dir]
    for candidate in candidates:
        if not candidate:
            continue
        path = _export_home(candidate)
        if os.path.exists(os.path.join(path, "tokenizer.json")):
            return path
    return hf_dir


def export_merged(run: dict) -> list[str]:
    out = os.path.join(RUN_DIR, "exports", "merged")
    os.makedirs(out, exist_ok=True)
    engine = run["engine"]["name"]
    import torch

    if engine == "minimind":
        repo = os.environ.get("MINIMIND_STUDIO_REPO") or ""
        if repo and repo not in sys.path:
            sys.path.insert(0, repo)
        cwd = os.getcwd()
        os.chdir(repo)
        try:
            from model.model_lora import apply_lora, merge_lora
            from model.model_minimind import MiniMindConfig, MiniMindForCausalLM

            base = run["base"]
            cfg = MiniMindConfig(
                hidden_size=base.get("hidden_size") or 768,
                num_hidden_layers=base.get("num_hidden_layers") or 8,
                use_moe=bool(base.get("use_moe")),
            )
            model = MiniMindForCausalLM(cfg)
            model.load_state_dict(torch.load(_export_home(base["path"]), map_location="cpu"), strict=False)
            apply_lora(model, rank=int(run["hyperparams"].get("lora_rank", 16)))
            merged_pth = os.path.join(out, "model_merged.pth")
            merge_lora(model, os.path.join(RUN_DIR, "lora.pth"), merged_pth)
        finally:
            os.chdir(cwd)
        merged_sd = torch.load(merged_pth, map_location="cpu")
    else:
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer

        base_dir = _export_home(run["base"]["path"])
        dtype_name = str(run.get("hyperparams", {}).get("dtype", "float16"))
        export_dtype = torch.bfloat16 if dtype_name == "bfloat16" else torch.float16
        model = AutoModelForCausalLM.from_pretrained(base_dir, torch_dtype=export_dtype, trust_remote_code=True)
        model = PeftModel.from_pretrained(model, os.path.join(RUN_DIR, "adapter"))
        model = model.merge_and_unload()
        model.save_pretrained(out, safe_serialization=True, max_shard_size="2GB")

        tok_dir = _tokenizer_dir(run, base_dir)
        tokenizer = AutoTokenizer.from_pretrained(tok_dir, trust_remote_code=True)
        tokenizer.save_pretrained(out)
        template_src = os.path.join(RUN_DIR, "chat_template.jinja")
        if not os.path.exists(template_src):
            template_src = os.path.join(base_dir, "chat_template.jinja")
        for name in ("chat_template.jinja", "generation_config.json"):
            src = template_src if name == "chat_template.jinja" else os.path.join(base_dir, name)
            if os.path.exists(src):
                shutil.copyfile(src, os.path.join(out, name))
        # 底座把 chat template 内嵌在 tokenizer_config.json 时（如 Qwen）也落一份独立文件
        template_out = os.path.join(out, "chat_template.jinja")
        if not os.path.exists(template_out):
            embedded = getattr(tokenizer, "chat_template", None)
            if isinstance(embedded, str) and embedded.strip():
                with open(template_out, "w", encoding="utf-8") as fh:
                    fh.write(embedded)
        return _files(out)

    hf_dir = _hf_export_dir(run)
    if not hf_dir:
        raise RuntimeError("缺少 transformers 底座目录（base.tokenizer_path），无法写成 safetensors 目录")
    from transformers import AutoModelForCausalLM

    hf_model = AutoModelForCausalLM.from_pretrained(hf_dir, trust_remote_code=True)
    try:
        hf_model.load_state_dict(merged_sd, strict=True)
    except RuntimeError as exc:
        raise RuntimeError(f"合并权重与 HF 架构键名不完全一致: {exc}") from exc
    hf_model = hf_model.half()
    hf_model.save_pretrained(out, safe_serialization=True, max_shard_size="2GB")
    from transformers import AutoTokenizer

    tok_dir = _tokenizer_dir(run, hf_dir)
    tokenizer = AutoTokenizer.from_pretrained(tok_dir, trust_remote_code=True)
    tokenizer.save_pretrained(out)
    # 落盘后再读回来做一次词表等价校验：save_pretrained 走的是另一条代码路径，
    # 一旦它把 added_tokens / 特殊 token 顺序写岔，导出物就与训练口径不再等价。
    reloaded = AutoTokenizer.from_pretrained(out, trust_remote_code=True)
    if dict(tokenizer.get_vocab()) != dict(reloaded.get_vocab()):
        raise RuntimeError(
            f"导出后的 tokenizer 与训练所用词表不一致（来源 {tok_dir}），拒绝产出不可用的 merged 目录"
        )
    # chat template 以本 run 训练/评测实际用的那份为准，其次才退回底座目录
    template_src = os.path.join(RUN_DIR, "chat_template.jinja")
    if not os.path.exists(template_src):
        template_src = os.path.join(hf_dir, "chat_template.jinja")
    for name in ("chat_template.jinja", "generation_config.json"):
        src = template_src if name == "chat_template.jinja" else os.path.join(hf_dir, name)
        if os.path.exists(src):
            shutil.copyfile(src, os.path.join(out, name))
    if os.path.exists(merged_pth):
        os.remove(merged_pth)
    return _files(out)


# --------------------------------------------------------------------------- #
# GGUF
# --------------------------------------------------------------------------- #
def _gguf_shim_script() -> str | None:
    """仓库自带的 GGUF 转换入口（给自训练词表补 pre-tokenizer 声明）。"""
    shim = Path(__file__).resolve().parents[3] / "tools" / "gguf_convert.py"
    return str(shim) if shim.exists() else None


def _llama_convert_script() -> str | None:
    path = os.environ.get("MINIMIND_STUDIO_LLAMA_CPP") or ""
    if not path:
        return None
    root = Path(path)
    # 也允许环境变量直接指向脚本文件（CI 里用假 converter 验证链路时很方便）
    if root.is_file() and root.suffix == ".py":
        return str(root)
    candidate = root / "convert_hf_to_gguf.py"
    if not candidate.exists():
        return None
    # 优先走我们的 shim：MiniMind 是自训练 6400 词表，官方脚本的指纹表必然查不到，
    # 直接用会以 NotImplementedError 失败（详见 tools/gguf_convert.py 的说明）。
    # 仅当目录确实是完整 llama.cpp（有 conversion 包）时才切，CI 的假 converter 仍走原样。
    if (root / "conversion" / "base.py").exists():
        shim = _gguf_shim_script()
        if shim:
            return shim
    return str(candidate)


def _converter_env() -> dict:
    """把 llama.cpp 自带的 gguf-py 加进 PYTHONPATH，避免依赖 pip 装的版本与仓库不匹配。"""
    env = dict(os.environ)
    extra = os.environ.get("MINIMIND_STUDIO_LLAMA_CPP_PYTHONPATH")
    if extra and Path(extra).is_dir():
        current = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = os.pathsep.join(p for p in (extra, current) if p)
    return env


def export_gguf(run: dict) -> list[str]:
    script = _llama_convert_script()
    if not script:
        raise RuntimeError(
            "未配置 llama.cpp：请把 llama.cpp 仓库路径写入 config.yaml 的 llama_cpp_dir"
            "（需要 convert_hf_to_gguf.py）"
        )
    merged = os.path.join(RUN_DIR, "exports", "merged")
    if not os.path.isdir(merged):
        export_merged(run)
    out = os.path.join(RUN_DIR, "exports", "gguf")
    os.makedirs(out, exist_ok=True)
    target = os.path.join(out, "model-f16.gguf")
    cmd = [sys.executable, script, merged, "--outfile", target, "--outtype", "f16"]
    proc = subprocess.run(
        cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", env=_converter_env()
    )
    if proc.returncode != 0:
        raise RuntimeError(f"convert_hf_to_gguf 失败: {(proc.stderr or proc.stdout)[-800:]}")
    files = [target]

    quantize = os.environ.get("MINIMIND_STUDIO_LLAMA_QUANTIZE") or ""
    if quantize and os.path.exists(quantize):
        raw_types = os.environ.get("MINIMIND_STUDIO_LLAMA_QUANT_TYPES") or "Q4_K_M"
        quant_types = [t.strip().upper() for t in raw_types.split(",") if t.strip()]
        for qtype in quant_types:
            q_target = os.path.join(out, f"model-{qtype.lower()}.gguf")
            q = subprocess.run(
                [quantize, target, q_target, qtype],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
            )
            if q.returncode == 0:
                files.append(q_target)
    return files


# --------------------------------------------------------------------------- #
# Ollama
# --------------------------------------------------------------------------- #
OLLAMA_TEMPLATE = """{{ if .System }}<|im_start|>system
{{ .System }}<|im_end|>
{{ end }}<|im_start|>user
{{ .Prompt }}<|im_end|>
<|im_start|>assistant
<think>

</think>

"""


def export_ollama(run: dict) -> list[str]:
    gguf_dir = os.path.join(RUN_DIR, "exports", "gguf")
    gguf = None
    if os.path.isdir(gguf_dir):
        for name in sorted(os.listdir(gguf_dir)):
            if name.endswith(".gguf"):
                gguf = name
                break
    if not gguf:
        raise RuntimeError("缺少 GGUF 产物：请先完成 gguf 导出（需要 llama.cpp）")
    out = os.path.join(RUN_DIR, "exports", "ollama")
    os.makedirs(out, exist_ok=True)
    params = run.get("eval", {})
    lines = [
        f"FROM ./../gguf/{gguf}",
        'TEMPLATE """' + OLLAMA_TEMPLATE + '"""',
        f"PARAMETER temperature {params.get('temperature', 0.0)}",
        f"PARAMETER top_p {params.get('top_p', 0.95)}",
        f"PARAMETER top_k {params.get('top_k', 50)}",
        f"PARAMETER num_predict {params.get('max_new_tokens', 96)}",
    ]
    modelfile = os.path.join(out, "Modelfile")
    with open(modelfile, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    readme = os.path.join(out, "README.txt")
    with open(readme, "w", encoding="utf-8") as fh:
        # 说明里只写相对路径：这个文件会进 archive/dist 并上传，manifest 校验
        # 只要发现绝对路径就直接拒绝发布（本地用户名/目录名不该跟着产物外流）。
        fh.write(
            "用法（在 run 目录下的 exports/ 里执行）：\n"
            "  cd ..                     # 进到 exports/\n"
            f"  ollama create {run['task_id']} -f ollama/Modelfile\n"
            f"  ollama run {run['task_id']}\n"
        )
    return [modelfile, readme]


EXPORTERS = {
    "lora": export_lora,
    "merged": export_merged,
    "gguf": export_gguf,
    "ollama": export_ollama,
}


def main(argv=None) -> int:
    global RUN_DIR
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--formats", default="lora")
    args = parser.parse_args(argv)
    RUN_DIR = os.path.abspath(args.run_dir)
    _isolate_stdout()
    run = _read_run()
    formats = [f.strip() for f in args.formats.split(",") if f.strip()]
    emit({"t": "stage", "stage": "exporting", "formats": formats, "total_steps": len(formats)})
    failed: dict[str, str] = {}
    done: list[str] = []
    for index, fmt in enumerate(formats, start=1):
        if fmt not in EXPORTERS:
            failed[fmt] = f"未知格式: {fmt}"
            continue
        _mark(fmt, "running")
        emit({"t": "log", "line": f"[export] {fmt} 开始"})
        try:
            files = EXPORTERS[fmt](run)
            size = sum(_dir_size(f) for f in files)
            _mark(fmt, "done", files=[os.path.relpath(f, RUN_DIR).replace("\\", "/") for f in files], bytes=size)
            done.append(fmt)
            emit({"t": "log", "line": f"[export] {fmt} 完成：{len(files)} 个文件 {size / 1e6:.2f} MB"})
        except Exception as exc:  # noqa: BLE001
            failed[fmt] = f"{type(exc).__name__}: {exc}"
            _mark(fmt, "failed", error=failed[fmt])
            emit({"t": "warn", "id": f"export.{fmt}", "message": failed[fmt]})
        emit({"t": "eval_step", "step": index, "total_steps": len(formats), "eta_s": 0})
    if done:
        emit({"t": "done", "stage": "exporting", "artifacts": done, "failed": failed})
        return 0
    emit({"t": "error", "code": "EXPORT", "message": "；".join(f"{k}: {v}" for k, v in failed.items())})
    return 1


if __name__ == "__main__":
    sys.exit(main())
