"""完整工具契约的消费端 —— 两阶段路由里「第 2 阶段」的骨架。

背景：51 个工具的完整 JSON Schema 存于 ``docs/tool-contract-full.json``，但训练时
不能用它 —— 实测把完整 schema 拼进 prompt 会把 tools 表从 2295 tokens 撑到 5293，
击穿 ``max_seq_len=2900``。所以训练侧用精简契约 + 带参样本教参数（见
``tools/augment_router_data.py``）。

但**推理侧的约束检查不需要把 schema 塞进 prompt**：模型生成完 ``{name, arguments}``
之后，在 CPU 上按完整契约过滤非法键、归一化类型、报告 required 缺失即可。这就是
两阶段拆分的低成本第一步：第 1 阶段小模型只负责选工具 + 粗抽取，第 2 阶段用确定性
规则把槽位收敛成合法调用。

默认关闭，通过 ``MINIMIND_STUDIO_CONTRACT_NORMALIZE=1`` 开启；开启后评测口径会变化
（``param_exact`` 不再是纯模型能力），因此必须在报告里标明，不可与历史 run 直接比较。
"""

from __future__ import annotations

import json
import os
from functools import lru_cache
from pathlib import Path
from typing import Any

from . import paths

CONTRACT_FILE = "docs/tool-contract-full.json"
ENABLE_ENV = "MINIMIND_STUDIO_CONTRACT_NORMALIZE"

_SCHEMA_TYPES = {"string", "integer", "number", "boolean", "array", "object"}


def contract_path() -> Path:
    return paths.REPO_ROOT / CONTRACT_FILE


def enabled() -> bool:
    return os.environ.get(ENABLE_ENV, "").strip().lower() in {"1", "true", "yes", "on"}


def load_contract(path: Path | str | None = None) -> dict[str, dict]:
    """返回 ``{工具名: {"properties": {...}, "required": [...]}}``。

    存档是扁平列表（``{name, description, parameters}``），不是 OpenAI 的
    ``{type:function,...}`` 包装；这里同时兼容两种形状，方便直接喂任务里的 tools.json。
    """
    source = Path(path) if path else contract_path()
    if not source.exists():
        raise FileNotFoundError(f"完整工具契约不存在: {source}")
    items = json.loads(source.read_text(encoding="utf-8"))
    if isinstance(items, dict):
        items = items.get("tools") or list(items.values())[0]
    out: dict[str, dict] = {}
    for item in items:
        fn = item.get("function", item) if isinstance(item, dict) else None
        if not fn or not fn.get("name"):
            continue
        params = fn.get("parameters") or {}
        out[str(fn["name"])] = {
            "properties": params.get("properties") or {},
            "required": list(params.get("required") or []),
        }
    return out


@lru_cache(maxsize=1)
def _cached_contract() -> dict[str, dict]:
    return load_contract()


def active_contract() -> dict[str, dict] | None:
    """归一化开关打开时返回契约，否则 ``None``（调用方据此跳过）。

    解析发生在逐样本路径上，不能每次都读一遍 51 个工具的 JSON。
    """
    if not enabled():
        return None
    try:
        return _cached_contract()
    except (FileNotFoundError, json.JSONDecodeError, OSError):
        return None


def env_for(eval_params: Any) -> dict[str, str]:
    """按 run 记录的评测参数生成子进程环境，让开关跟着 run 走而不是跟着 shell 走。"""
    flag = getattr(eval_params, "contract_normalize", None)
    if flag is None and isinstance(eval_params, dict):
        flag = eval_params.get("contract_normalize")
    return {ENABLE_ENV: "1"} if flag else {}


def apply_for(eval_params: Any) -> None:
    """进程内聚合时对齐同一个开关（子进程已通过 env_for 继承）。"""
    if env_for(eval_params):
        os.environ[ENABLE_ENV] = "1"
    else:
        os.environ.pop(ENABLE_ENV, None)


def verify_contract(tools_path: Path | str, contract: dict[str, dict] | None = None) -> list[str]:
    """校验完整契约与训练用精简契约的工具名集合一致、schema 形状合法。"""
    contract = contract if contract is not None else load_contract()
    raw = json.loads(Path(tools_path).read_text(encoding="utf-8"))
    if isinstance(raw, dict):
        raw = raw.get("tools") or list(raw.values())[0]
    names = {
        str((t.get("function", t) if isinstance(t, dict) else {}).get("name"))
        for t in raw
    }
    names.discard("None")
    problems: list[str] = []
    for name in sorted(names - set(contract)):
        problems.append(f"tools.json 里的 {name} 没有完整契约")
    for name in sorted(set(contract) - names):
        problems.append(f"完整契约里的 {name} 不在 tools.json 中")
        continue
    for name, entry in contract.items():
        for key, spec in entry["properties"].items():
            kind = spec.get("type") if isinstance(spec, dict) else None
            if kind not in _SCHEMA_TYPES:
                problems.append(f"{name}.{key} 的 type 非法: {kind!r}")
        for key in entry["required"]:
            if key not in entry["properties"]:
                problems.append(f"{name} 的 required 键 {key} 不在 properties 里")
    return problems


def _coerce(value: Any, kind: str) -> tuple[Any, bool]:
    """按声明类型做无损归一化；返回 ``(值, 是否成功)``。"""
    if kind == "string":
        if isinstance(value, str):
            return value, True
        return value, False
    if kind == "integer":
        if isinstance(value, bool):
            return value, False
        if isinstance(value, int):
            return value, True
        if isinstance(value, float) and value.is_integer():
            return int(value), True
        if isinstance(value, str) and value.strip().lstrip("+-").isdigit():
            return int(value.strip()), True
        return value, False
    if kind == "number":
        if isinstance(value, bool):
            return value, False
        if isinstance(value, (int, float)):
            return value, True
        try:
            return float(str(value).strip()), True
        except (TypeError, ValueError):
            return value, False
    if kind == "boolean":
        if isinstance(value, bool):
            return value, True
        if isinstance(value, str) and value.strip().lower() in {"true", "false", "1", "0"}:
            return value.strip().lower() in {"true", "1"}, True
        return value, False
    expected = list if kind == "array" else dict
    return value, isinstance(value, expected)


def normalize_arguments(
    name: str,
    arguments: dict | None,
    contract: dict[str, dict] | None = None,
    *,
    drop_unknown: bool = True,
) -> tuple[dict, list[str]]:
    """按契约归一化一次调用的参数，返回 ``(参数, 问题描述列表)``。"""
    contract = contract if contract is not None else load_contract()
    args = dict(arguments or {})
    entry = contract.get(name)
    if entry is None:
        return args, [f"未知工具 {name}"]
    problems: list[str] = []
    properties = entry["properties"]
    for key in list(args):
        if key not in properties:
            problems.append(f"非法参数 {key}")
            if drop_unknown:
                args.pop(key)
    for key, spec in properties.items():
        if key not in args:
            continue
        kind = spec.get("type") if isinstance(spec, dict) else None
        if kind not in _SCHEMA_TYPES:
            continue
        value, ok = _coerce(args[key], kind)
        if ok:
            if value != args[key] or type(value) is not type(args[key]):
                problems.append(f"{key} 归一化: {args[key]!r} → {value!r}")
            args[key] = value
        else:
            problems.append(f"{key} 类型不符: 期望 {kind}, 实际 {args[key]!r}")
            # 可选参数抽错就直接丢掉：实测模型会把上一个槽位的值重复塞进下一个
            # （如 {"file_path": "a.ts", "offset": "a.ts"}），留着只会让整条调用不合法；
            # 必填的保留原值，交给上层按「缺参数/类型错」明确报错。
            if key not in entry["required"]:
                args.pop(key)
                problems.append(f"{key} 已丢弃（类型不符且非必填）")
    for key in entry["required"]:
        if key not in args or args[key] in (None, "", []):
            problems.append(f"缺少必填参数 {key}")
    return args, problems


def normalize_generation(
    text: str, contract: dict[str, dict] | None = None
) -> tuple[str, list[str]]:
    """归一化模型输出文本；解析失败时原样返回，不吞掉错误。

    支持三种常见形状：``{name, arguments}``、``{"tool_calls": [...]}``、``[{...}]``。
    """
    contract = contract if contract is not None else load_contract()
    try:
        payload = json.loads(text)
    except (json.JSONDecodeError, TypeError):
        return text, ["输出不是合法 JSON，跳过契约归一化"]

    def _one(call: dict) -> tuple[dict, list[str]]:
        fn = call.get("function", call) if isinstance(call, dict) else {}
        name = fn.get("name")
        raw_args = fn.get("arguments")
        if isinstance(raw_args, str):
            try:
                raw_args = json.loads(raw_args)
            except json.JSONDecodeError:
                raw_args = {}
        args, problems = normalize_arguments(str(name), raw_args, contract)
        if "function" in call:
            return {**call, "function": {**fn, "arguments": args}}, problems
        return {**call, "arguments": args}, problems

    problems: list[str] = []
    if isinstance(payload, list):
        normalized, problems = [], []
        for call in payload:
            out, issues = _one(call)
            normalized.append(out)
            problems.extend(issues)
    elif isinstance(payload, dict) and isinstance(payload.get("tool_calls"), list):
        normalized, issues_list = [], []
        for call in payload["tool_calls"]:
            out, issues = _one(call)
            normalized.append(out)
            issues_list.extend(issues)
        return json.dumps({**payload, "tool_calls": normalized}, ensure_ascii=False), issues_list
    elif isinstance(payload, dict):
        out, problems = _one(payload)
        return json.dumps(out, ensure_ascii=False), problems
    else:
        return text, ["输出 JSON 不是对象/数组"]

    return json.dumps(normalized, ensure_ascii=False), problems
