"""模板展开：把意图目录（catalog.md）展开成训练样本。

catalog.md 的格式（见 ``templates/tool-call-router/catalog.md``）::

    ## file_read
    desc: 读取文件内容
    params: path, start_line, end_line
    examples:
    - 读取 src/main/index.ts => {"path": "src/main/index.ts"}
    - 帮我看看 README.md => {"path": "README.md"}

展开规则：

1. 每个样例直接作为一条样本（保留 args，参数监督不丢）；
2. 用安全的前缀/后缀做说法扩展，直到预算；
3. 同一句话如果既有空参数变体又有参数样例，只保留参数最完整的那条（同句异标必须消失）；
4. 按种子打散并跨意图交错，避免连续同标签。
"""

from __future__ import annotations

import json
import random
import re
from dataclasses import dataclass, field
from pathlib import Path

from ..data import normalize_target_arguments, to_disk_row

PREFIXES = ["", "请", "帮我", "麻烦你", "我想", "能不能"]
SUFFIXES = ["", "。", "，谢谢"]


@dataclass
class Example:
    text: str
    arguments: dict = field(default_factory=dict)


@dataclass
class Intent:
    name: str
    description: str = ""
    params: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    examples: list[Example] = field(default_factory=list)


def _parse_args_json(raw: str) -> dict:
    raw = raw.strip()
    if not raw or raw == "{}":
        return {}
    try:
        value = json.loads(raw)
    except json.JSONDecodeError:
        return {}
    return value if isinstance(value, dict) else {}


def parse_catalog(text: str) -> list[Intent]:
    intents: list[Intent] = []
    current: Intent | None = None
    in_examples = False
    for raw_line in text.splitlines():
        line = raw_line.rstrip()
        if not line.strip():
            continue
        heading = re.match(r"^##\s+([A-Za-z0-9_.-]+)\s*$", line)
        if heading:
            current = Intent(name=heading.group(1))
            intents.append(current)
            in_examples = False
            continue
        if current is None:
            continue
        stripped = line.strip()
        if stripped.startswith("desc:"):
            current.description = stripped[5:].strip()
            in_examples = False
        elif stripped.startswith("params:"):
            current.params = [p.strip() for p in stripped[7:].split(",") if p.strip()]
            in_examples = False
        elif stripped.startswith("note:"):
            current.notes.append(stripped[5:].strip())
            in_examples = False
        elif stripped.startswith("examples:"):
            in_examples = True
        elif in_examples and stripped.startswith("- "):
            body = stripped[2:].strip()
            if "=>" in body:
                text_part, args_part = body.split("=>", 1)
                current.examples.append(Example(text_part.strip(), _parse_args_json(args_part)))
            else:
                current.examples.append(Example(body))
        elif stripped.startswith("- "):
            current.notes.append(stripped[2:].strip())
    return intents


def _variant_texts(base: str, count: int) -> list[str]:
    """确定性地生成 ``count`` 个说法（含原文），只用安全的礼貌前后缀。"""
    if count <= 1:
        return [base]
    out: list[str] = []
    seen: set[str] = set()
    for suffix in SUFFIXES:
        for prefix in PREFIXES:
            candidate = f"{prefix}{base}{suffix}" if prefix else f"{base}{suffix}"
            if candidate not in seen:
                seen.add(candidate)
                out.append(candidate)
            if len(out) >= count:
                return out
    return out


def make_row(
    system_prompt: str,
    tools: list[dict],
    text: str,
    name: str,
    arguments: dict,
    kind: str = "tool_call_router",
) -> dict:
    sys_msg = {"role": "system", "content": system_prompt, "tools": tools}
    if kind == "tool_call_router":
        assistant: dict = {
            "role": "assistant",
            "content": "",
            "tool_calls": [{"function": {"name": name, "arguments": arguments}}],
        }
    else:
        assistant = {"role": "assistant", "content": name}
    return to_disk_row([sys_msg, {"role": "user", "content": text}, assistant])


def _example_variants(intent: Intent, limit: int) -> list[tuple[str, dict]]:
    """把样例扩成若干说法，参数原样继承；按样例轮转分配配额。"""
    if not intent.examples or limit <= 0:
        return []
    variants: list[tuple[str, dict]] = []
    seen: set[str] = set()
    cursor = 0
    produced = True
    while len(variants) < limit and produced:
        produced = False
        for example in intent.examples:
            texts = _variant_texts(example.text, cursor + 1)
            if cursor >= len(texts):
                continue
            text = texts[cursor]
            produced = True
            key = " ".join(text.split())
            if key in seen:
                continue
            seen.add(key)
            variants.append((text, dict(example.arguments)))
            if len(variants) >= limit:
                break
        cursor += 1
    return variants


def expand(
    *,
    system_prompt: str,
    tools: list[dict],
    catalog_text: str,
    variants_per_intent: int = 12,
    param_samples_per_intent: int = 8,
    unknown_min: int = 10,
    kind: str = "tool_call_router",
    seed: int = 42,
) -> list[dict]:
    intents = parse_catalog(catalog_text)
    if not intents:
        raise ValueError("catalog.md 里没有解析到任何意图（需要 '## 意图名' 段落）")

    tool_names = {t["function"]["name"] for t in tools}
    rows: list[dict] = []

    for intent in intents:
        if intent.name not in tool_names and intent.name != "unknown":
            raise ValueError(f"catalog 里的意图 {intent.name} 不在 tools.json 中")

        budget = unknown_min if intent.name == "unknown" else variants_per_intent
        param_budget = 0 if intent.name == "unknown" else param_samples_per_intent
        variants = _example_variants(intent, budget + param_budget)
        if not variants:
            raise ValueError(f"意图 {intent.name} 没有任何 examples")

        # 参数样例优先，同句只保留参数最完整的那条
        variants.sort(key=lambda v: (-len(normalize_target_arguments(v[1])), len(v[0])))
        kept: dict[str, dict] = {}
        for text, args in variants:
            key = " ".join(text.split())
            clean = normalize_target_arguments(args)
            if key in kept and len(clean) <= len(normalize_target_arguments(kept[key])):
                continue
            kept[key] = clean

        for text, args in kept.items():
            rows.append(make_row(system_prompt, tools, text, intent.name, args, kind))

    # 跨意图交错，保证相邻样本不总是同一类
    rng = random.Random(seed)
    buckets: dict[str, list[dict]] = {}
    for row in rows:
        buckets.setdefault(_label_of(row), []).append(row)
    order = list(buckets)
    rng.shuffle(order)
    for bucket in buckets.values():
        rng.shuffle(bucket)
    mixed: list[dict] = []
    while any(buckets.values()):
        for label in order:
            if buckets[label]:
                mixed.append(buckets[label].pop())
    return mixed


def _label_of(row: dict) -> str:
    calls = row["conversations"][-1].get("tool_calls")
    if isinstance(calls, str):
        calls = json.loads(calls)
    if calls:
        return calls[0]["function"]["name"]
    return "(content)"


def load_catalog_file(path: Path) -> str:
    return Path(path).read_text(encoding="utf-8")


def catalog_from_jsonl(path: Path, limit_per_intent: int = 24) -> str:
    """把已有数据集反推成 catalog.md（导入历史数据时用）。"""
    from ..data import read_jsonl, target_call, user_text

    rows = read_jsonl(path)
    grouped: dict[str, list[tuple[str, dict]]] = {}
    for row in rows:
        call = target_call(row["conversations"])
        if not call:
            continue
        text = user_text(row["conversations"]).strip()
        if not text:
            continue
        grouped.setdefault(call["name"], []).append((text, call.get("arguments") or {}))

    lines = ["# 意图清单（从数据集反推）", ""]
    for name in sorted(grouped, key=lambda n: (-len(grouped[n]), n)):
        examples = grouped[name]
        params: list[str] = []
        for _, args in examples:
            for key in args:
                if key not in params:
                    params.append(key)
        lines.append(f"## {name}")
        lines.append(f"desc: {name}（导入自数据集，共 {len(examples)} 条）")
        if params:
            lines.append(f"params: {', '.join(params)}")
        lines.append("examples:")
        seen: set[str] = set()
        for text, args in examples:
            if text in seen:
                continue
            seen.add(text)
            payload = json.dumps(normalize_target_arguments(args), ensure_ascii=False)
            lines.append(f"- {text} => {payload}")
            if len(seen) >= limit_per_intent:
                break
        lines.append("")
    return "\n".join(lines)
