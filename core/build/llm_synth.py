"""LLM 合成：通过 OpenAI 兼容端点补充说法与参数，产出进审核队列。"""

from __future__ import annotations

import asyncio
import json
import os
import random
import re
from dataclasses import dataclass

from ..data import normalize_target_arguments
from ..spec import LLMConfig, TaskSpec
from .template import Intent, make_row

SYSTEM_PROMPT = """你是训练数据生成器。严格按用户给的 JSON Schema 输出，禁止输出解释、Markdown 或代码块围栏。
只输出一个 JSON 数组。"""


@dataclass
class SynthSample:
    text: str
    intent: str
    arguments: dict


def _extract_json_array(text: str) -> list:
    text = text.strip()
    fence = re.search(r"```(?:json)?\s*(.*?)```", text, re.S)
    if fence:
        text = fence.group(1).strip()
    start, end = text.find("["), text.rfind("]")
    if start == -1 or end == -1 or end < start:
        raise ValueError("响应里没有 JSON 数组")
    return json.loads(text[start : end + 1])


def _clean_sentences(values: list) -> list[str]:
    out: list[str] = []
    for value in values:
        if not isinstance(value, str):
            continue
        text = " ".join(value.split())
        if 2 <= len(text) <= 200:
            out.append(text)
    return out


async def _post_chat(cfg: LLMConfig, messages: list[dict], api_key: str | None) -> str:
    import httpx

    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    payload = {
        "model": cfg.model,
        "messages": messages,
        "temperature": 0.8,
        "top_p": 0.95,
        "max_tokens": 2048,
        "stream": False,
    }
    url = cfg.endpoint.rstrip("/") + "/chat/completions"
    async with httpx.AsyncClient(timeout=cfg.timeout_s) as client:
        resp = await client.post(url, json=payload, headers=headers)
        if resp.status_code >= 400:
            raise RuntimeError(f"LLM 端点返回 {resp.status_code}: {resp.text[:300]}")
        data = resp.json()
    try:
        return data["choices"][0]["message"]["content"] or ""
    except (KeyError, IndexError) as exc:
        raise RuntimeError(f"LLM 响应结构异常: {str(data)[:300]}") from exc


def _build_messages(intent: Intent, task: TaskSpec, count: int, known_texts: set[str]) -> list[dict]:
    schema = {
        "intent": intent.name,
        "description": intent.description,
        "params": intent.params,
        "count": count,
        "avoid": sorted(known_texts)[:40],
    }
    user = f"""为工具 `{intent.name}` 生成 {count} 条用户请求，覆盖不同说法与参数值。

约束：
- 只输出 JSON 数组，元素形如 {{"text": "...", "arguments": {{...}}}}
- arguments 只允许这些键：{intent.params or "（无参数，输出 {}）"}
- 不要重复 avoid 里的说法
- 中文口语，不要出现工具名本身

任务上下文：
{json.dumps(schema, ensure_ascii=False, indent=2)}

工具描述：{_tool_desc(task, intent.name)}"""
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}]


def _tool_desc(task: TaskSpec, name: str) -> str:
    for tool in task.tools():
        fn = tool["function"]
        if fn["name"] == name:
            return fn.get("description", "")
    return ""


async def synthesize_intent(
    task: TaskSpec,
    intent: Intent,
    cfg: LLMConfig,
    target: int,
    known_texts: set[str],
    seed: int,
) -> list[SynthSample]:
    api_key = os.environ.get(cfg.api_key_env) if cfg.api_key_env else None
    rng = random.Random(f"{seed}:{intent.name}")
    produced: list[SynthSample] = []
    seen = set(known_texts)
    batches = max(1, (target + cfg.samples_per_call - 1) // cfg.samples_per_call)
    for batch in range(batches):
        want = min(cfg.samples_per_call, target - len(produced))
        if want <= 0:
            break
        messages = _build_messages(intent, task, want, seen)
        last_error = ""
        for attempt in range(cfg.retries + 1):
            try:
                content = await _post_chat(cfg, messages, api_key)
                items = _extract_json_array(content)
                break
            except Exception as exc:  # noqa: BLE001 - 重试后再抛出
                last_error = str(exc)
                await asyncio.sleep(min(8.0, 0.8 * (2**attempt)) + rng.random() * 0.2)
        else:
            raise RuntimeError(f"意图 {intent.name} 第 {batch + 1} 批合成失败: {last_error}")

        for item in items:
            if not isinstance(item, dict):
                continue
            text = " ".join(str(item.get("text", "")).split())
            if not text or text in seen or len(text) > 200:
                continue
            args = item.get("arguments")
            if not isinstance(args, dict):
                args = {}
            args = {
                k: v
                for k, v in normalize_target_arguments(args).items()
                if not intent.params or k in intent.params
            }
            seen.add(text)
            produced.append(SynthSample(text=text, intent=intent.name, arguments=args))
            if len(produced) >= target:
                break
    return produced[:target]


async def synthesize(
    task: TaskSpec,
    intents: list[Intent],
    per_intent: int,
    seed: int = 42,
    endpoints: list[Intent] | None = None,
) -> list[dict]:
    """并发为每个意图合成样本，返回可直接入库的训练行。"""
    from ..llm import preflight

    # 只探测一次：51 个意图并发时避免每个都打一次 /v1/models。
    # 端点不可达 / 模型名不对时在这里就给出可执行指引，而不是等重试完抛 51 条一样的错。
    cfg = preflight(task.generation.llm)
    tool_names = set(task.tool_names())
    todo = [i for i in intents if i.name in tool_names and i.name != "unknown"]
    if not todo:
        return []

    sem = asyncio.Semaphore(max(1, cfg.max_concurrency))

    async def one(intent: Intent) -> list[SynthSample]:
        async with sem:
            return await synthesize_intent(task, intent, cfg, per_intent, set(), seed)

    results = await asyncio.gather(*(one(i) for i in todo), return_exceptions=True)
    rows: list[dict] = []
    errors: list[str] = []
    for intent, result in zip(todo, results):
        if isinstance(result, Exception):
            errors.append(f"{intent.name}: {result}")
            continue
        for sample in result:
            rows.append(
                make_row(
                    task.system_prompt(),
                    task.tools(),
                    sample.text,
                    sample.intent,
                    sample.arguments,
                    task.kind,
                )
            )
    if not rows and errors:
        raise RuntimeError("全部意图合成失败：" + "；".join(errors[:3]))
    return rows
