"""数据集行的读写与归一化。

训练数据只有一种形态：``{"conversations": [...]}``（minimind SFTDataset 的输入）。
行内的 ``tools`` / ``tool_calls`` 可能是 JSON 字符串（上游就是这么写的），这里统一解析；
写回时仍按上游期望的字符串形态序列化。
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable

ROLE_KEYS = ("system", "user", "assistant", "tool")


def read_jsonl(path: Path) -> list[dict]:
    rows: list[dict] = []
    with open(path, "r", encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, 1):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path.name}:{lineno} 不是合法 JSON: {exc}") from exc
    return rows


def write_jsonl(path: Path, rows: Iterable[dict]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            n += 1
    return n


def _as_obj(value: Any) -> Any:
    if isinstance(value, str):
        try:
            return json.loads(value)
        except json.JSONDecodeError:
            return value
    return value


def normalize_conversations(conversations: list[dict]) -> list[dict]:
    out: list[dict] = []
    for msg in conversations:
        item = dict(msg)
        for key in ("tools", "tool_calls"):
            if key in item and isinstance(item[key], str):
                item[key] = _as_obj(item[key])
        out.append(item)
    return out


def normalize_row(row: dict) -> dict:
    conv = row.get("conversations")
    if not isinstance(conv, list) or not conv:
        raise ValueError("每行必须含非空 conversations 数组")
    return {"conversations": normalize_conversations(conv)}


def to_disk_row(conversations: list[dict]) -> dict:
    """转成训练文件里的形态：tools / tool_calls 用 JSON 字符串。"""
    conv: list[dict] = []
    for msg in conversations:
        item = {k: v for k, v in msg.items() if v is not None}
        for key in ("tools", "tool_calls"):
            if key in item and not isinstance(item[key], str):
                item[key] = json.dumps(item[key], ensure_ascii=False)
        conv.append(item)
    return {"conversations": conv}


def system_message(conversations: list[dict]) -> dict | None:
    for msg in conversations:
        if msg.get("role") == "system":
            return msg
    return None


def user_text(conversations: list[dict]) -> str:
    for msg in conversations:
        if msg.get("role") == "user":
            content = msg.get("content")
            return content if isinstance(content, str) else ""
    return ""


def tools_of(conversations: list[dict]) -> list[dict] | None:
    sys_msg = system_message(conversations)
    if not sys_msg:
        return None
    tools = _as_obj(sys_msg.get("tools"))
    return tools if isinstance(tools, list) else None


def last_assistant(conversations: list[dict]) -> dict | None:
    for msg in reversed(conversations):
        if msg.get("role") == "assistant":
            return msg
    return None


def target_call(conversations: list[dict]) -> dict | None:
    """取 assistant 目标里的工具调用：``{"name": str, "arguments": dict}``。"""
    msg = last_assistant(conversations)
    if not msg:
        return None
    calls = _as_obj(msg.get("tool_calls"))
    if isinstance(calls, list) and calls:
        call = calls[0]
        fn = call.get("function") if isinstance(call, dict) else None
        if fn:
            args = _as_obj(fn.get("arguments"))
            return {"name": fn.get("name"), "arguments": args if isinstance(args, dict) else {}}
        if call.get("name"):
            args = _as_obj(call.get("arguments"))
            return {"name": call.get("name"), "arguments": args if isinstance(args, dict) else {}}
    return None


def target_content(conversations: list[dict]) -> str:
    msg = last_assistant(conversations)
    if not msg:
        return ""
    content = msg.get("content")
    return content if isinstance(content, str) else ""


def target_label(conversations: list[dict]) -> str | None:
    """分类/路由任务的标签：工具名或 assistant 文本（strip 后）。"""
    call = target_call(conversations)
    if call and call.get("name"):
        return str(call["name"])
    text = target_content(conversations).strip()
    return text or None


def normalize_target_arguments(args: dict | None) -> dict:
    """参数比较前做一次规范化：去掉空值、把嵌套结构键排序（json.dumps sort_keys）。"""
    if not args:
        return {}
    cleaned = {k: v for k, v in args.items() if v not in ("", None, [], {})}
    return json.loads(json.dumps(cleaned, ensure_ascii=False, sort_keys=True))


def arguments_key(args: dict | None) -> str:
    return json.dumps(normalize_target_arguments(args), ensure_ascii=False, sort_keys=True)


def conversation_key(conversations: list[dict]) -> str:
    """「同一句话」的判定键：system + user 文本，忽略 tools 与空白差异。"""
    sys_msg = system_message(conversations)
    sys_text = (sys_msg or {}).get("content") or ""
    return " ".join(f"{sys_text}\n{user_text(conversations)}".split())


def label_key(conversations: list[dict]) -> str:
    call = target_call(conversations)
    if call:
        return f"{call['name']}|{arguments_key(call.get('arguments'))}"
    return f"(content)|{target_content(conversations).strip()}"
