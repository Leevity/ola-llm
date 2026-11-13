"""数据集类型推断与需求量估算（``POST /api/analyze``）。

输入：一段 jsonl 的路径、或直接给几行样本。输出：任务类型、必需字段、推荐超参估算。
"""

from __future__ import annotations

import json
from pathlib import Path

from .data import (
    normalize_row,
    normalize_target_arguments,
    target_call,
    target_label,
    user_text,
)
from .spec import TaskSpec, sha256_file
from .tokens import TokenizerAdapter, suggested_max_seq_len


def detect_kind(rows: list[dict]) -> tuple[str, list[str]]:
    roles = {tuple(m.get("role") for m in r["conversations"]) for r in rows}
    has_calls = any(target_call(r["conversations"]) for r in rows)
    has_tools = any(
        isinstance(m.get("tools"), (list, str)) for r in rows for m in r["conversations"]
    )
    if has_calls and has_tools:
        return "tool_call_router", ["conversations", "system.tools", "assistant.tool_calls"]
    if has_calls:
        return "sft_chat", ["conversations", "assistant.tool_calls"]
    if all(len(r) >= 2 for r in roles):
        labels = {target_label(r["conversations"]) for r in rows}
        if len(labels) < max(len(rows) // 2, 2):
            return "classification", ["conversations", "assistant.content(label)"]
    return "sft_chat", ["conversations"]


def guess_catalog(rows: list[dict]) -> list[dict]:
    """从样本里抽出意图清单（给任务编辑器一键生成 catalog 用）。"""
    grouped: dict[str, dict] = {}
    for row in rows:
        call = target_call(row["conversations"])
        name = call["name"] if call else target_label(row["conversations"])
        if not name:
            continue
        item = grouped.setdefault(name, {"name": name, "count": 0, "params": [], "examples": []})
        item["count"] += 1
        for key in normalize_target_arguments((call or {}).get("arguments")):
            if key not in item["params"]:
                item["params"].append(key)
        if len(item["examples"]) < 5:
            item["examples"].append(user_text(row["conversations"])[:120])
    return sorted(grouped.values(), key=lambda i: (-i["count"], i["name"]))


def analyze_rows(
    rows: list[dict],
    tokenizer: TokenizerAdapter | None = None,
    max_seq_len: int = 2700,
) -> dict:
    kind, fields = detect_kind(rows)
    catalog = guess_catalog(rows)
    intents = [c for c in catalog if c["name"] != "unknown"]
    lengths = []
    if tokenizer is not None:
        for row in rows:
            tools = row["conversations"][0].get("tools") if row["conversations"] else None
            if isinstance(tools, str):
                try:
                    tools = json.loads(tools)
                except json.JSONDecodeError:
                    tools = None
            lengths.append(len(tokenizer.encode(tokenizer.render(row["conversations"], tools=tools))))
    tokens_max = max(lengths) if lengths else 0
    rows_needed = sum(max(0, 8 - c["count"]) for c in intents)
    return {
        "kind": kind,
        "requiredFields": fields,
        "rows": len(rows),
        "intents": catalog,
        "tokensMin": min(lengths) if lengths else 0,
        "tokensMax": tokens_max,
        "suggestedMaxSeqLen": suggested_max_seq_len(tokens_max) if tokens_max else max_seq_len,
        "estimate": {
            "suggestedRows": max(len(rows), len(intents) * 8 + 10),
            "rowsToAdd": rows_needed,
            "paramCoverage": round(
                sum(1 for r in rows if normalize_target_arguments((target_call(r["conversations"]) or {}).get("arguments")))
                / max(len([r for r in rows if (target_call(r["conversations"]) or {}).get("name") not in (None, "unknown")]), 1),
                4,
            ),
        },
    }


def analyze_source(source: str) -> dict:
    path = Path(source).expanduser()
    if not path.exists():
        raise FileNotFoundError(f"找不到数据源: {source}")
    rows = []
    if path.is_dir():
        for child in sorted(path.glob("*.jsonl")):
            rows.extend(json.loads(l) for l in child.read_text(encoding="utf-8").splitlines() if l.strip())
    else:
        rows = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
    rows = [normalize_row(r) for r in rows]
    return {"source": str(path), "sha256": sha256_file(path) if path.is_file() else None, **analyze_rows(rows)}


def analyze_task(task: TaskSpec, tokenizer_dir: Path | str) -> dict:
    from .build.review import dataset_rows
    from .tokens import TokenizerAdapter

    rows = dataset_rows(task)
    tokenizer = TokenizerAdapter.from_dir(tokenizer_dir) if rows else None
    result = analyze_rows(rows, tokenizer)
    result["taskId"] = task.id
    return result
