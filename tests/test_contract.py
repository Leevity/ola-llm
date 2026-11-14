"""完整工具契约（两阶段路由第 2 阶段骨架）的回归测试：无需 GPU / 权重。"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from core import contract, paths
from core.data import read_jsonl

TOOLS = paths.TEMPLATES_DIR / "tool-call-router" / "tools.json"


def test_full_contract_covers_every_tool():
    loaded = contract.load_contract()
    assert len(loaded) == 51
    assert contract.verify_contract(TOOLS, loaded) == []
    assert loaded["file_read"]["required"] == ["file_path"]


def test_v2_dataset_only_uses_declared_param_names():
    """数据教参数的前提：每条样本的参数键都能在完整契约里找到定义。"""
    loaded = contract.load_contract()
    rows = read_jsonl(paths.REPO_ROOT / "legacy" / "data" / "sft_router_v2.jsonl")
    assert len(rows) >= 762
    undeclared: set[tuple[str, str]] = set()
    with_params = 0
    for row in rows:
        call = json.loads(row["conversations"][-1]["tool_calls"])[0]
        args = call.get("arguments") or {}
        if args:
            with_params += 1
        declared = set(loaded.get(call["name"], {}).get("properties", {}))
        undeclared.update((call["name"], key) for key in args if key not in declared)
    assert undeclared == set()
    assert with_params / len(rows) > 0.6


def test_normalize_arguments_coerces_and_drops_unknown():
    loaded = contract.load_contract()
    args, problems = contract.normalize_arguments(
        "file_read",
        {"file_path": "a.txt", "offset": "3", "bogus": 1, "limit": "x"},
        loaded,
    )
    # offset 可归一成整数 → 保留；limit 是整数但给了 "x"，且非必填 → 直接丢弃，
    # 否则这条调用必然被工具层拒绝（实测模型会重复上一个槽位的值进下一个槽位）
    assert args == {"file_path": "a.txt", "offset": 3}
    assert any("非法参数 bogus" in p for p in problems)
    assert any("归一化" in p for p in problems)
    assert any("类型不符" in p for p in problems)
    assert any("limit 已丢弃" in p for p in problems)


def test_normalize_arguments_keeps_bad_required_value():
    """必填参数类型不符时保留原值，让上层按「缺参数/类型错」明确报错，而不是悄悄静默。"""
    loaded = contract.load_contract()
    args, problems = contract.normalize_arguments(
        "file_read", {"file_path": [1, 2]}, loaded
    )
    assert args == {"file_path": [1, 2]}
    assert any("file_path 类型不符" in p for p in problems)


def test_normalize_arguments_reports_required():
    loaded = contract.load_contract()
    _args, problems = contract.normalize_arguments("file_read", {}, loaded)
    assert any("缺少必填参数 file_path" in p for p in problems)


@pytest.mark.parametrize(
    "text",
    [
        '{"name":"file_read","arguments":{"file_path":"a.txt","offset":"3"}}',
        '{"tool_calls":[{"function":{"name":"file_read","arguments":{"file_path":"a.txt","offset":"3"}}}]}',
        '[{"name":"file_read","arguments":{"file_path":"a.txt","offset":"3"}}]',
    ],
)
def test_normalize_generation_handles_all_shapes(text):
    loaded = contract.load_contract()
    out, problems = contract.normalize_generation(text, loaded)
    assert '"offset": 3' in out
    assert any("归一化" in p for p in problems)


def test_normalize_generation_keeps_unparseable_output():
    loaded = contract.load_contract()
    out, problems = contract.normalize_generation("not json", loaded)
    assert out == "not json" and problems


def test_enabled_only_when_opted_in(monkeypatch):
    monkeypatch.delenv(contract.ENABLE_ENV, raising=False)
    assert contract.enabled() is False
    monkeypatch.setenv(contract.ENABLE_ENV, "1")
    assert contract.enabled() is True


def test_verify_contract_detects_drift(tmp_path: Path):
    loaded = contract.load_contract()
    broken = dict(loaded)
    broken.pop("file_read")
    problems = contract.verify_contract(TOOLS, broken)
    assert any("file_read" in p for p in problems)
