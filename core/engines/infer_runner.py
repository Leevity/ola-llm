"""Playground 推理子进程：一次请求一个进程（冷启动 5–15s），跑完即退出。

为什么不常驻：训练/评测/导出都是「用完就还显存」的子进程，留一个常驻 worker 会
一直占着显存，把下一次训练挤掉。冷启动的代价换来行为一致。

输出是一行 JSON（独立的事件通道），其余日志走 stderr：

    {"t":"result","text":"...","pred":{...}|null,"parsed":true,"elapsed_s":1.2,...}
    {"t":"error","code":"NO_LORA","message":"..."}

``temperature <= 0`` 时 ``do_sample=False``（贪心解码），保证同样的 prompt 复现同样结果。
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

if __package__ in (None, ""):
    sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..")))
    from core.engines import minimind_runner as runner_mod
else:
    from . import minimind_runner as runner_mod

RUN_DIR = None
_OUT = None


def out(obj: dict) -> None:
    """结果走独立通道，避免被上游 Logger 的 print 污染。"""
    global _OUT
    if _OUT is None:
        _OUT = os.fdopen(os.dup(1), "w", encoding="utf-8", buffering=1)
        os.dup2(2, 1)
        sys.stdout = sys.stderr
    _OUT.write(json.dumps(obj, ensure_ascii=False) + "\n")
    _OUT.flush()


def _read_run() -> dict:
    import yaml

    return yaml.safe_load(open(os.path.join(RUN_DIR, "run.yaml"), encoding="utf-8"))


def _first_row(run: dict) -> dict | None:
    path = os.path.join(RUN_DIR, run["dataset"]["file"])
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                return json.loads(line)
    return None


def _system_and_tools(run: dict) -> tuple[str, list[dict] | None]:
    row = _first_row(run) or {}
    system = ""
    tools = None
    for msg in row.get("conversations", []):
        if msg.get("role") != "system":
            continue
        system = msg.get("content") or ""
        raw = msg.get("tools")
        if isinstance(raw, str):
            try:
                raw = json.loads(raw)
            except json.JSONDecodeError:
                raw = None
        if isinstance(raw, list):
            tools = raw
        break
    return system, tools


def _prompt(tokenizer, system: str, user: str, tools: list[dict] | None) -> str:
    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": user})
    kwargs = {"tokenize": False, "add_generation_prompt": True, "tools": tools}
    try:
        return tokenizer.apply_chat_template(messages, open_thinking=False, **kwargs)
    except TypeError:
        return tokenizer.apply_chat_template(messages, **kwargs)


def _load(run: dict):
    """返回 ``(model, tokenizer, device, torch)``；两种引擎都在这里收敛。"""
    engine = (run.get("engine") or {}).get("name", "minimind")
    if engine == "hf_peft":
        import torch
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer

        from core.paths import expand_home

        base_dir = str(expand_home(run["base"]["path"]))
        tokenizer = AutoTokenizer.from_pretrained(base_dir, trust_remote_code=True)
        model = AutoModelForCausalLM.from_pretrained(
            base_dir, torch_dtype=torch.float16, trust_remote_code=True
        )
        adapter = os.path.join(RUN_DIR, "adapter")
        if not os.path.isdir(adapter):
            raise FileNotFoundError("缺少 adapter/ 目录，无法推理")
        model = PeftModel.from_pretrained(model, adapter)
        device = "cuda" if torch.cuda.is_available() else "cpu"
        return model.to(device).eval(), tokenizer, device, torch

    mods = runner_mod._load_repo(os.environ.get("MINIMIND_STUDIO_REPO", ""))
    from . import minimind_model

    model, tokenizer, device, _ = minimind_model.load_lora_model(mods, run, RUN_DIR)
    return model, tokenizer, device, mods["torch"]


def infer(
    prompt: str,
    *,
    max_new: int = 96,
    temperature: float = 0.0,
    top_p: float = 0.95,
    top_k: int = 50,
) -> int:
    started = time.time()
    run = _read_run()
    system, tools = _system_and_tools(run)

    try:
        model, tokenizer, device, torch = _load(run)
    except Exception as exc:  # noqa: BLE001 - 加载失败也要给 UI 一个结构化结果
        code = getattr(exc, "code", "LOAD")
        out({"t": "error", "code": code, "message": f"{type(exc).__name__}: {exc}"})
        return 2

    from core.eval import parse_tool_call

    try:
        rendered = _prompt(tokenizer, system, prompt, tools)
        inputs = tokenizer(rendered, return_tensors="pt").to(device)
        kwargs = {
            "max_new_tokens": max_new,
            "do_sample": temperature > 0,
            "pad_token_id": tokenizer.pad_token_id or tokenizer.eos_token_id,
            "eos_token_id": tokenizer.eos_token_id,
        }
        if temperature > 0:
            kwargs.update({"temperature": temperature, "top_p": top_p, "top_k": top_k})
        with torch.no_grad():
            ids = model.generate(inputs.input_ids, attention_mask=inputs.attention_mask, **kwargs)
        text = tokenizer.decode(ids[0][inputs.input_ids.shape[1] :], skip_special_tokens=False)
    except Exception as exc:  # noqa: BLE001
        out({"t": "error", "code": "GENERATE", "message": f"{type(exc).__name__}: {exc}"})
        return 1

    pred = parse_tool_call(text)
    out(
        {
            "t": "result",
            "text": text.strip()[:2000],
            "pred": pred,
            "parsed": pred is not None,
            "prompt_tokens": int(inputs.input_ids.shape[1]),
            "elapsed_s": round(time.time() - started, 1),
            "peak_vram_mb": int(torch.cuda.max_memory_reserved() / (1024 * 1024))
            if torch.cuda.is_available()
            else 0,
        }
    )
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--max-new-tokens", type=int, default=96)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--top-k", type=int, default=50)
    known = parser.parse_args()
    RUN_DIR = os.path.abspath(known.run_dir)
    sys.exit(
        infer(
            known.prompt,
            max_new=known.max_new_tokens,
            temperature=known.temperature,
            top_p=known.top_p,
            top_k=known.top_k,
        )
    )
