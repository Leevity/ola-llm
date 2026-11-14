"""minimind 引擎的评测子进程：逐条预测，把原始结果写成 ``eval_raw.jsonl``。

固定 ``temperature/top_p/top_k/seed``，同配置两次结果一致；聚合逻辑在 ``core/eval.py``，
这样 CLI 与页面看到的是同一份结果。
"""

from __future__ import annotations

import os
import sys
import time
import json

# 允许 ``python -m core.engines.minimind_eval_runner`` 与直接运行两种方式
if __package__ in (None, ""):
    sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..")))
    from core.engines import minimind_runner as runner_mod
else:
    from . import minimind_runner as runner_mod


def _read_jsonl(path: str) -> list[dict]:
    if not os.path.exists(path):
        return []
    rows = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def _gold(row: dict) -> tuple[str | None, dict]:
    assistant = next(
        (m for m in reversed(row["conversations"]) if m.get("role") == "assistant"), {}
    )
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
        return fn.get("name"), args or {}
    content = (assistant.get("content") or "").strip()
    return (content or None), {}


def _prompt(tokenizer, row: dict) -> str:
    conv = row["conversations"]
    system = next((m for m in conv if m.get("role") == "system"), None)
    user = next((m for m in conv if m.get("role") == "user"), None)
    tools = None
    if system:
        tools = system.get("tools")
        if isinstance(tools, str):
            try:
                tools = json.loads(tools)
            except json.JSONDecodeError:
                tools = None
    messages = []
    if system:
        messages.append({"role": "system", "content": system.get("content", "")})
    messages.append({"role": "user", "content": (user or {}).get("content", "")})
    return tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, open_thinking=False, tools=tools
    )


def _gen_kwargs(
    *, max_new: int, temperature: float, top_p: float, top_k: int, tokenizer
) -> dict:
    """构造交给上游 ``MiniMindForCausalLM.generate()`` 的解码参数。

    **踩过的坑**：上游 ``model_minimind.py`` 的 ``generate`` 是无条件
    ``logits = outputs.logits[:, -1, :] / temperature``，并不检查 ``do_sample``。
    评测默认贪心（``temperature=0.0``）时，这一步会把正 logit 除成 ``+inf``、
    负的除成 ``-inf``、恰好为 0 的变成 ``nan``，argmax 拿到的全是垃圾——实测
    762 条样本的第一 token 全是 ``<|im_end|>``，准确率恒为 0。

    所以贪心路径必须显式传 ``temperature=1.0`` 让这一步成为恒等变换，并把
    ``top_k=0`` / ``top_p=1.0`` 关掉，保证是「纯 argmax」而不是「先截断再 argmax」。
    """
    greedy = temperature <= 0
    pad_id = tokenizer.pad_token_id
    if pad_id is None:
        pad_id = tokenizer.eos_token_id  # pad 缺省时用 eos，避免 generate 里 None 崩
    kwargs: dict = {
        "max_new_tokens": max_new,
        "do_sample": not greedy,
        "pad_token_id": pad_id,
        "eos_token_id": tokenizer.eos_token_id,
    }
    if greedy:
        kwargs.update({"temperature": 1.0, "top_p": 1.0, "top_k": 0})
    else:
        kwargs.update({"temperature": temperature, "top_p": top_p, "top_k": top_k})
    return kwargs


def _plan_jobs(run_dir: str, run: dict) -> tuple[list[tuple[str, str, int, dict]], dict[str, int]]:
    """三段评测的作业表：``(kind, 文件名, 行号, 行)``。

    单列成函数是为了让「job 形状」能被无 GPU 的单测覆盖 —— 这里曾经写成二元组，
    训练跑完才在评测阶段炸掉。
    """
    dataset = _read_jsonl(os.path.join(run_dir, run["dataset"]["file"]))
    holdout = _read_jsonl(os.path.join(run_dir, "holdout.jsonl"))
    general = _read_jsonl(os.path.join(run_dir, "generalization.jsonl"))

    jobs = (
        [("backtest", run["dataset"]["file"], i, r) for i, r in enumerate(dataset)]
        + [("holdout", "holdout.jsonl", i, r) for i, r in enumerate(holdout)]
        + [("generalization", "generalization.jsonl", i, r) for i, r in enumerate(general)]
    )
    splits = {"train": len(dataset), "holdout": len(holdout), "generalization": len(general)}
    return jobs, splits


def evaluate() -> int:
    emit = runner_mod.emit
    run = runner_mod._read_run()
    run_dir = runner_mod.RUN_DIR
    params = run.get("eval", {})
    max_new = int(params.get("max_new_tokens", 96))
    temperature = float(params.get("temperature", 0.0))
    top_p = float(params.get("top_p", 0.95))
    top_k = int(params.get("top_k", 50))
    seed = int(params.get("seed", 42))

    mods = runner_mod._load_repo(os.environ.get("MINIMIND_STUDIO_REPO", ""))
    torch = mods["torch"]
    from . import minimind_model

    try:
        model, tokenizer, device, _tok_dir = minimind_model.load_lora_model(mods, run, run_dir)
    except minimind_model.ModelLoadError as exc:
        emit({"t": "error", "code": exc.code, "message": exc.message})
        return 2

    from .base import apply_chat_template

    if apply_chat_template(tokenizer, run_dir):
        emit({"t": "log", "line": "[eval] 使用任务声明的 chat template 覆盖"})

    jobs, splits = _plan_jobs(run_dir, run)
    emit(
        {
            "t": "stage",
            "stage": "evaluating",
            "total_steps": len(jobs),
            "rows": splits["train"],
            "splits": splits,
        }
    )

    from core.eval import parse_tool_call

    raw_path = os.path.join(run_dir, "eval_raw.jsonl")
    started = time.time()
    failures = 0

    with open(raw_path, "w", encoding="utf-8") as raw:
        for index, (kind, source_file, row_index, row) in enumerate(jobs, start=1):
            # 每条样本单独定种：只在开头 setup_seed 一次时，样本顺序/数量一变，
            # 后面所有抽样结果都跟着变，分数不可复现。
            mods["setup_seed"](seed + index)
            g_name, g_args = _gold(row)
            text = next(
                (m.get("content", "") for m in row["conversations"] if m.get("role") == "user"),
                "",
            )
            try:
                prompt = _prompt(tokenizer, row)
                inputs = tokenizer(prompt, return_tensors="pt").to(device)
                with torch.no_grad():
                    ids = model.generate(
                        inputs.input_ids,
                        attention_mask=inputs.attention_mask,
                        **_gen_kwargs(
                            max_new=max_new,
                            temperature=temperature,
                            top_p=top_p,
                            top_k=top_k,
                            tokenizer=tokenizer,
                        ),
                    )
                response = tokenizer.decode(
                    ids[0][inputs.input_ids.shape[1] :], skip_special_tokens=False
                )
            except Exception as exc:  # noqa: BLE001 - 单条失败不终止整轮
                failures += 1
                response = ""
                emit({"t": "warn", "id": "eval.sample", "message": f"#{index} 推理失败: {exc}"})

            record = {
                "kind": kind,
                "origin": {"file": source_file, "row": row_index},
                "index": index - 1,
                "text": text,
                "gt": {"name": g_name, "arguments": g_args},
                "gtName": g_name,
                "pred": parse_tool_call(response),
                "raw": response.strip()[:1000],
            }
            raw.write(json.dumps(record, ensure_ascii=False) + "\n")
            raw.flush()
            if index % 10 == 0 or index == len(jobs):
                elapsed = time.time() - started
                emit(
                    {
                        "t": "eval_step",
                        "step": index,
                        "total_steps": len(jobs),
                        "eta_s": int(elapsed / index * (len(jobs) - index)),
                        "gpu_mem_mb": int(torch.cuda.max_memory_reserved() / (1024 * 1024))
                        if torch.cuda.is_available()
                        else 0,
                    }
                )

    emit(
        {
            "t": "done",
            "stage": "evaluating",
            "artifacts": ["eval_raw.jsonl"],
            "elapsed_s": round(time.time() - started, 1),
            "failures": failures,
        }
    )
    return 0


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--repo", required=True)
    parsed = parser.parse_args()
    runner_mod.RUN_DIR = os.path.abspath(parsed.run_dir)
    runner_mod._isolate_stdout()
    sys.exit(evaluate())
