"""从数据里反推工具参数 schema（**只推导，不回写**）。

``tools.json`` 里 51 个工具一个都没写 ``parameters``，模型学不到「参数长什么样」。
直接写回会换掉 ``tools_sha256``，让历史 run 的指纹全部失效，所以这里只做三件事：

1. 推导每个工具的参数键、类型、是否必需；
2. 生成可复制的 JSON Schema 片段，供人自己贴进 ``tools.json``；
3. 体检时 warn 出来（缺 schema、类型冲突、catalog 未声明的键）。

推导完全基于训练数据里出现过的 ``arguments``，没有观测到的键不会凭空出现。
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict

from .data import normalize_target_arguments, target_call

TYPE_ORDER = ("string", "number", "boolean", "object", "array")
REQUIRED_RATIO = 0.9
ENUM_MAX_VALUES = 8
ENUM_MIN_SAMPLES = 3


def _json_type(value) -> str:
    if isinstance(value, bool):
        return "boolean"
    if isinstance(value, (int, float)):
        return "number"
    if isinstance(value, str):
        return "string"
    if isinstance(value, list):
        return "array"
    if isinstance(value, dict):
        return "object"
    return "string"


def _rows_for(call: dict) -> dict:
    return normalize_target_arguments(call.get("arguments") or {})


def derive_schema(tools: list[dict], rows: list[dict]) -> dict[str, dict]:
    """返回 ``{tool_name: {samples, keys, required, properties, conflicts, enums}}``。"""
    calls_by_tool: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        call = target_call(row["conversations"])
        if not call or not call.get("name"):
            continue
        calls_by_tool[str(call["name"])].append(_rows_for(call))

    out: dict[str, dict] = {}
    for tool in tools:
        fn = tool.get("function") or {}
        name = fn.get("name")
        if not name:
            continue
        samples = calls_by_tool.get(name, [])
        key_counts: Counter[str] = Counter()
        types: dict[str, Counter[str]] = defaultdict(Counter)
        values: dict[str, Counter[str]] = defaultdict(Counter)
        for args in samples:
            for key, value in args.items():
                key_counts[key] += 1
                types[key][_json_type(value)] += 1
                if isinstance(value, str) and len(value) <= 40:
                    values[key][value] += 1

        properties: dict[str, dict] = {}
        conflicts: list[dict] = []
        enums: dict[str, list[str]] = {}
        for key, counts in sorted(types.items()):
            ranked = [t for t, _ in counts.most_common()]
            if len(ranked) > 1:
                conflicts.append({"key": key, "types": ranked, "counts": dict(counts)})
            entry: dict = {"type": ranked[0] if ranked else "string"}
            if len(ranked) > 1:
                entry["types"] = ranked
            if ranked and ranked[0] == "string":
                distinct = values.get(key, Counter())
                if ENUM_MIN_SAMPLES <= sum(distinct.values()) and len(distinct) <= ENUM_MAX_VALUES:
                    enums[key] = sorted(distinct)
                    entry["enum_candidates"] = enums[key]
            properties[key] = entry

        threshold = REQUIRED_RATIO * len(samples) if samples else 0
        required = sorted(k for k, c in key_counts.items() if samples and c >= threshold)
        out[name] = {
            "name": name,
            "samples": len(samples),
            "hasParameters": bool(fn.get("parameters")),
            "keys": sorted(key_counts),
            "keyCounts": dict(sorted(key_counts.items(), key=lambda kv: (-kv[1], kv[0]))),
            "required": required,
            "properties": properties,
            "conflicts": conflicts,
            "enums": enums,
        }
    return out


def build_schema(tool: str, entries: dict) -> dict:
    entry = entries[tool]
    schema = {"type": "object", "properties": entry["properties"]}
    if entry["required"]:
        schema["required"] = entry["required"]
    return schema


def describe(derived: dict[str, dict], *, only_missing: bool = False) -> str:
    """生成可复制的 JSON 片段：``{tool_name: schema}``。"""
    payload: dict[str, dict] = {}
    for name, entry in derived.items():
        if only_missing and entry["hasParameters"]:
            continue
        if not entry["properties"]:
            continue
        payload[name] = build_schema(name, derived)
    return json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True)


def summary(derived: dict[str, dict]) -> dict:
    total = len(derived)
    with_schema = sum(1 for e in derived.values() if e["hasParameters"])
    with_params = sum(1 for e in derived.values() if e["properties"])
    conflicts = sum(len(e["conflicts"]) for e in derived.values())
    return {
        "tools": total,
        "hasParameters": with_schema,
        "missingParameters": total - with_schema,
        "withObservedParams": with_params,
        "typeConflicts": conflicts,
    }


def catalog_mismatches(derived: dict[str, dict], catalog_params: dict[str, set[str]]) -> list[dict]:
    """数据里出现、但 catalog 的 ``params:`` 没声明的键（以及反过来声明了却没数据）。"""
    out: list[dict] = []
    for name, entry in derived.items():
        declared = catalog_params.get(name)
        if not declared:
            continue
        observed = set(entry["keys"])
        extra = sorted(observed - declared)
        missing = sorted(declared - observed)
        if extra or missing:
            out.append({"tool": name, "undeclared": extra, "unobserved": missing})
    return out
