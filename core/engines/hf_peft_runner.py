"""HF + peft 子进程入口：训练（含 probe）与评测。

数据集格式与 minimind 完全一致（``conversations`` + ``tools``），渲染用底座自带
chat template，loss 只对 assistant 段计算；产物是 peft 标准 adapter。
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

from core.engines import padding

RUN_DIR = None
EVENT_OUT = None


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


def _read_rows() -> list[dict]:
    return _read_jsonl(os.path.join(RUN_DIR, _read_run()["dataset"]["file"]))


def _read_jsonl(path: str) -> list[dict]:
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def _messages(row: dict) -> tuple[list[dict], list[dict] | None]:
    tools = None
    msgs: list[dict] = []
    for msg in row["conversations"]:
        item = {k: v for k, v in msg.items() if k != "tools"}
        if msg.get("role") == "system" and msg.get("tools"):
            tools = msg["tools"]
            if isinstance(tools, str):
                tools = json.loads(tools)
        if isinstance(item.get("tool_calls"), str):
            item["tool_calls"] = json.loads(item["tool_calls"])
        msgs.append(item)
    return msgs, tools


def _find_last(haystack: list[int], needle: list[int]) -> int:
    last = -1
    for i in range(len(haystack) - len(needle) + 1):
        if haystack[i : i + len(needle)] == needle:
            last = i
    return last


def _as_token_ids(rendered) -> list[int]:
    if isinstance(rendered, dict):
        rendered = rendered.get("input_ids", [])
    return list(rendered)


def _encode_sample(tokenizer, row: dict, max_len: int) -> tuple[list[int], list[int]]:
    """渲染整段对话，只对最后一个 assistant 段打标签。

    优先用「截断到最后一条 assistant 之前 + add_generation_prompt=True」求前缀长度，
    天然兼容 Qwen(ChatML)、Gemma/FunctionGemma(<start_of_turn>model)、Llama3 等任意模板；
    仅当前缀不完全对齐时，再回退到常见 assistant 起始标记搜索。
    """
    messages, tools = _messages(row)
    ids = _as_token_ids(
        tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=False, tools=tools)
    )
    labels = [-100] * len(ids)

    start = -1
    last_asst = next((i for i in range(len(messages) - 1, -1, -1) if messages[i].get("role") == "assistant"), -1)
    if last_asst > 0:
        try:
            prefix = _as_token_ids(
                tokenizer.apply_chat_template(
                    messages[:last_asst], tokenize=True, add_generation_prompt=True, tools=tools
                )
            )
            if 0 < len(prefix) < len(ids) and ids[: len(prefix)] == prefix:
                start = len(prefix)
        except Exception:  # noqa: BLE001
            start = -1

    if start < 0:
        for marker in (
            "<|im_start|>assistant",
            "<start_of_turn>model",
            "<|start_header_id|>assistant<|end_header_id|>",
        ):
            header = tokenizer.encode(marker, add_special_tokens=False)
            if not header:
                continue
            idx = _find_last(ids, header)
            if idx >= 0:
                start = idx + len(header)
                while start < len(ids) and tokenizer.decode(ids[start : start + 1]).strip() in ("", "\\n"):
                    start += 1
                break

    if 0 <= start < len(ids):
        labels[start:] = ids[start:]
    ids = ids[:max_len]
    labels = labels[:max_len]
    return ids, labels


def _gold(row: dict) -> dict:
    assistant = next((m for m in reversed(row["conversations"]) if m.get("role") == "assistant"), {})
    calls = assistant.get("tool_calls")
    if isinstance(calls, str):
        try:
            calls = json.loads(calls)
        except json.JSONDecodeError:
            calls = None
    if calls:
        fn = calls[0].get("function") or calls[0]
        args = fn.get("arguments")
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except json.JSONDecodeError:
                args = {}
        return {"name": fn.get("name"), "arguments": args or {}}
    return {"name": (assistant.get("content") or "").strip() or None, "arguments": {}}


def train(probe: bool = False, resume: bool = False) -> int:
    run = _read_run()
    hp = run["hyperparams"]
    from core.paths import expand_home

    base_dir = str(expand_home(run["base"]["path"]))
    try:
        import torch
        from peft import LoraConfig, PeftModel, get_peft_model
        from torch.utils.data import DataLoader, Dataset
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except Exception as exc:  # noqa: BLE001
        emit({"t": "error", "code": "IMPORT", "message": f"缺少依赖: {exc}（pip install peft accelerate）"})
        return 2

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype_name = str(hp.get("dtype", "float16"))
    use_bf16 = dtype_name == "bfloat16" and device == "cuda"
    use_fp16 = dtype_name == "float16" and device == "cuda"
    amp_dtype = torch.bfloat16 if use_bf16 else (torch.float16 if use_fp16 else None)
    tokenizer = AutoTokenizer.from_pretrained(base_dir, trust_remote_code=True)
    from .base import apply_chat_template

    if apply_chat_template(tokenizer, RUN_DIR):
        emit({"t": "log", "line": "[train] 使用任务声明的 chat template 覆盖"})
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(base_dir, torch_dtype=amp_dtype, trust_remote_code=True)

    adapter_dir = os.path.join(RUN_DIR, "adapter")
    if resume and os.path.isdir(adapter_dir):
        model = PeftModel.from_pretrained(model, adapter_dir, is_trainable=True)
    else:
        # LoRA 细节全部来自 run.yaml 的 HyperParams，因此进指纹：改了就会触发新 run。
        rank = int(hp.get("lora_rank", 16))
        alpha = int(hp.get("lora_alpha") or 0) or rank * 2
        dropout = float(hp.get("lora_dropout", 0.05))
        targets = hp.get("target_modules") or [
            "q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"
        ]
        model = get_peft_model(
            model,
            LoraConfig(
                r=rank,
                lora_alpha=alpha,
                lora_dropout=dropout,
                bias="none",
                task_type="CAUSAL_LM",
                target_modules=list(targets),
            ),
        )
    model.to(device)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    emit({"t": "info", "message": f"LoRA {trainable / 1e6:.3f}M / {total / 1e6:.2f}M（{trainable / total * 100:.2f}%）"})

    rows = _read_rows()
    max_len = int(hp["max_seq_len"])
    bs = int(hp["batch_size"])
    epochs = int(hp["epochs"])
    pad_strategy = str(hp.get("pad_strategy", "fixed"))
    if pad_strategy not in padding.STRATEGIES:
        emit({"t": "error", "code": "PREPARE", "message": f"未知的 pad_strategy: {pad_strategy}"})
        return 2
    encoded = [(i, l) for i, l in (_encode_sample(tokenizer, r, max_len) for r in rows) if any(x != -100 for x in l)]
    if not encoded:
        emit({"t": "error", "code": "DATA", "message": "所有样本都没有可训练的 assistant 目标"})
        return 2

    class SftRows(Dataset):
        def __len__(self):
            return len(encoded)

        def __getitem__(self, index):
            return encoded[index]

    def collate(batch):
        pad = tokenizer.pad_token_id or 0
        rows_ids, rows_labels = padding.pad_batch(
            batch, pad_strategy, max_len, pad, multiple=padding.BUCKET_MULTIPLE
        )
        width = len(rows_ids[0])
        mask = [[1] * len(ids) + [0] * (width - len(ids)) for ids, _ in batch]
        return {
            "input_ids": torch.tensor(rows_ids),
            "labels": torch.tensor(rows_labels),
            "attention_mask": torch.tensor(mask),
        }

    steps_per_epoch = max(1, len(encoded) // bs)
    total_steps = steps_per_epoch * epochs

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=float(hp["learning_rate"])
    )
    scaler = torch.cuda.amp.GradScaler(enabled=use_fp16)
    start_epoch = 0
    state_path = os.path.join(RUN_DIR, "resume.pt")
    if resume and os.path.exists(state_path):
        state = torch.load(state_path, map_location="cpu")
        optimizer.load_state_dict(state["optimizer"])
        start_epoch = int(state.get("epoch", 0))

    emit(
        {
            "t": "stage",
            "stage": "training",
            "total_steps": total_steps,
            "rows": len(encoded),
            "pad_strategy": pad_strategy,
        }
    )
    loader = DataLoader(SftRows(), batch_size=bs, shuffle=True, collate_fn=collate)

    if probe:
        model.train()
        batch = next(iter(loader))
        batch = {k: v.to(device) for k, v in batch.items()}
        try:
            out = model(**batch)
            out.loss.backward()
        except torch.cuda.OutOfMemoryError as exc:  # type: ignore[attr-defined]
            emit({"t": "error", "code": "OOM", "message": f"probe 阶段显存不足: {exc}", "suggested": {"batch_size": max(1, bs // 2)}})
            return 3
        peak = int(torch.cuda.max_memory_reserved() / (1024 * 1024)) if torch.cuda.is_available() else 0
        total_vram = int(torch.cuda.get_device_properties(0).total_memory / (1024 * 1024)) if torch.cuda.is_available() else 0
        emit(
            {
                "t": "probe",
                "ok": (peak / total_vram < 0.9) if total_vram else True,
                "peak_vram_mb": peak,
                "total_vram_mb": total_vram,
                "ratio": round(peak / total_vram, 3) if total_vram else 0,
                "suggested": {"batch_size": max(1, bs // 2)} if total_vram and peak / total_vram >= 0.9 else {},
            }
        )
        return 0

    started = time.time()
    global_step = 0
    peak = 0
    try:
        for epoch in range(start_epoch, epochs):
            model.train()
            for batch in loader:
                batch = {k: v.to(device) for k, v in batch.items()}
                with torch.autocast("cuda", dtype=amp_dtype or torch.float16, enabled=bool(amp_dtype)):
                    out = model(**batch)
                    loss = out.loss / int(hp.get("accumulation_steps", 1))
                scaler.scale(loss).backward()
                if (global_step + 1) % int(hp.get("accumulation_steps", 1)) == 0:
                    # fp16 下必须先 unscale_ 再裁剪，否则裁的是放大过的梯度，等于没裁。
                    # grad_clip 与 minimind 引擎共用同一个字段、同一个默认值 1.0。
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(
                        [p for p in model.parameters() if p.requires_grad],
                        float(hp.get("grad_clip", 1.0)),
                    )
                    scaler.step(optimizer)
                    scaler.update()
                    optimizer.zero_grad(set_to_none=True)
                global_step += 1
                if torch.cuda.is_available():
                    peak = max(peak, int(torch.cuda.max_memory_reserved() / (1024 * 1024)))
                if global_step % max(1, int(hp.get("log_interval", 1))) == 0 or global_step == total_steps:
                    elapsed = time.time() - started
                    emit(
                        {
                            "t": "step",
                            "step": global_step,
                            "total_steps": total_steps,
                            "epoch": epoch + 1,
                            "loss": round(float(loss.item()) * int(hp.get("accumulation_steps", 1)), 5),
                            "lr": optimizer.param_groups[0]["lr"],
                            "sec_per_step": round(elapsed / max(global_step, 1), 3),
                            "eta_s": int(elapsed / max(global_step, 1) * (total_steps - global_step)),
                            "gpu_mem_mb": peak,
                        }
                    )
            os.makedirs(adapter_dir, exist_ok=True)
            model.save_pretrained(adapter_dir)
            torch.save({"optimizer": optimizer.state_dict(), "epoch": epoch + 1}, state_path)
            emit({"t": "epoch", "epoch": epoch + 1, "epochs": epochs, "loss": round(float(loss.item()), 5)})
        tokenizer.save_pretrained(adapter_dir)
        src = os.path.join(adapter_dir, "adapter_model.safetensors")
        if os.path.exists(src):
            import shutil

            shutil.copyfile(src, os.path.join(RUN_DIR, "adapter_model.safetensors"))
        emit({"t": "done", "stage": "training", "artifacts": ["adapter_model.safetensors", "adapter"], "elapsed_s": round(time.time() - started, 1)})
        return 0
    except torch.cuda.OutOfMemoryError as exc:  # type: ignore[attr-defined]
        emit({"t": "error", "code": "OOM", "message": f"CUDA out of memory: {exc}", "suggested": {"batch_size": max(1, bs // 2)}})
        return 3
    except Exception as exc:  # noqa: BLE001
        emit({"t": "error", "code": "TRAIN", "message": f"{type(exc).__name__}: {exc}"})
        return 1


def evaluate() -> int:
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    run = _read_run()
    params = run.get("eval", {})
    temperature = float(params.get("temperature", 0.0))
    seed = int(params.get("seed", 42))
    from core.paths import expand_home

    base_dir = str(expand_home(run["base"]["path"]))
    tokenizer = AutoTokenizer.from_pretrained(base_dir, trust_remote_code=True)
    from .base import apply_chat_template

    if apply_chat_template(tokenizer, RUN_DIR):
        emit({"t": "log", "line": "[eval] 使用任务声明的 chat template 覆盖"})
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype_name = str(run.get("hyperparams", {}).get("dtype", "float16"))
    eval_dtype = (torch.bfloat16 if dtype_name == "bfloat16" else torch.float16) if device == "cuda" else None
    model = AutoModelForCausalLM.from_pretrained(base_dir, torch_dtype=eval_dtype, trust_remote_code=True)
    model = PeftModel.from_pretrained(model, os.path.join(RUN_DIR, "adapter"))
    model = model.to(device).eval()

    rows = _read_rows()
    holdout = _read_jsonl(os.path.join(RUN_DIR, "holdout.jsonl"))
    general = _read_jsonl(os.path.join(RUN_DIR, "generalization.jsonl"))

    from ..eval import parse_tool_call

    jobs = (
        [("backtest", os.path.join(RUN_DIR, run["dataset"]["file"]), i, r) for i, r in enumerate(rows)]
        + [("holdout", os.path.join(RUN_DIR, "holdout.jsonl"), i, r) for i, r in enumerate(holdout)]
        + [("generalization", os.path.join(RUN_DIR, "generalization.jsonl"), i, r) for i, r in enumerate(general)]
    )
    emit({"t": "stage", "stage": "evaluating", "total_steps": len(jobs), "rows": len(rows)})
    started = time.time()
    with open(os.path.join(RUN_DIR, "eval_raw.jsonl"), "w", encoding="utf-8") as raw:
        for cursor, (kind, source_file, row_index, row) in enumerate(jobs):
            index = cursor + 1
            # 与 minimind 引擎一致：逐样本定种，评测可复现；默认贪心解码与 Playground 对齐
            torch.manual_seed(seed + index)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(seed + index)
            messages, tools = _messages(row)
            prompt = tokenizer.apply_chat_template(
                [m for m in messages if m.get("role") in ("system", "user")],
                tokenize=False,
                add_generation_prompt=True,
                tools=tools,
            )
            inputs = tokenizer(prompt, return_tensors="pt").to(device)
            gen_kwargs = {
                "max_new_tokens": int(params.get("max_new_tokens", 96)),
                "do_sample": temperature > 0,
                "pad_token_id": tokenizer.pad_token_id or tokenizer.eos_token_id,
            }
            if temperature > 0:
                gen_kwargs.update(
                    {
                        "temperature": temperature,
                        "top_p": float(params.get("top_p", 0.95)),
                        "top_k": int(params.get("top_k", 50)),
                    }
                )
            with torch.no_grad():
                out = model.generate(**inputs, **gen_kwargs)
            text = tokenizer.decode(out[0][inputs["input_ids"].shape[1] :], skip_special_tokens=False)
            gold = _gold(row)
            raw.write(
                json.dumps(
                    {
                        "kind": kind,
                        "origin": {"file": source_file, "row": row_index},
                        "index": index,
                        "text": next((m.get("content", "") for m in row["conversations"] if m.get("role") == "user"), ""),
                        "gt": gold,
                        "gtName": gold.get("name"),
                        "pred": parse_tool_call(text),
                        "raw": text.strip()[:1000],
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
            raw.flush()
            if index % 10 == 0 or index == len(jobs):
                elapsed = time.time() - started
                emit(
                    {
                        "t": "eval_step",
                        "step": index,
                        "total_steps": len(jobs),
                        "eta_s": int(elapsed / index * (len(jobs) - index)),
                    }
                )
    emit({"t": "done", "stage": "evaluating", "artifacts": ["eval_raw.jsonl"], "elapsed_s": round(time.time() - started, 1)})
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--mode", default="train", choices=["train", "eval"])
    parser.add_argument("--probe", action="store_true")
    parser.add_argument("--resume", action="store_true")
    known, _rest = parser.parse_known_args()
    RUN_DIR = os.path.abspath(known.run_dir)
    _isolate_stdout()
    if known.mode == "eval":
        sys.exit(evaluate())
    sys.exit(train(probe=known.probe, resume=known.resume))
