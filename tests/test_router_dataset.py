"""路由数据集契约的回归保护：带参覆盖率、文本唯一性、精简契约一致性。"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
V2 = ROOT / "legacy" / "data" / "sft_router_v2.jsonl"
ORIGINAL = ROOT / "legacy" / "data" / "sft_router.jsonl"
CONTRACT = ROOT / "docs" / "tool-contract-full.json"
COMPACT = ROOT / "templates" / "tool-call-router" / "tools.json"


def _rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _call(row: dict) -> dict:
    return json.loads(row["conversations"][-1]["tool_calls"])[0]


def test_v2_dataset_is_a_strict_superset_with_param_coverage():
    rows = _rows(V2)
    original = _rows(ORIGINAL)
    assert len(rows) > len(original) >= 300

    texts = [next(m["content"] for m in r["conversations"] if m["role"] == "user") for r in rows]
    assert len(set(texts)) == len(texts), "用户文本不能重复"
    assert set(next(m["content"] for m in r["conversations"] if m["role"] == "user") for r in original) <= set(texts)

    with_params = sum(1 for r in rows if _call(r).get("arguments"))
    assert with_params / len(rows) > 0.5, "带参样本必须过半，否则模型学不到参数抽取"

    counts: Counter = Counter()
    for row in rows:
        for key in (_call(row).get("arguments") or {}):
            counts[key] += 1
    assert len(counts) >= 40
    assert min(counts.values()) >= 10, f"参数名样本不足: {[x for x in counts.items() if x[1] < 10]}"


def test_compact_contract_stays_within_budget():
    """精简契约不能被「顺手补全」成完整 schema：那会击穿 max_seq_len=2900。"""
    compact = json.loads(COMPACT.read_text(encoding="utf-8"))
    full = json.loads(CONTRACT.read_text(encoding="utf-8"))
    assert len(compact) == len(full) == 51
    assert all("parameters" not in item["function"] for item in compact)
    with_schema = sum(1 for item in full if (item.get("parameters") or {}).get("properties"))
    assert with_schema >= 40, "完整契约存档必须保留 parameters，供导出/换更大底座时使用"
    assert {i["function"]["name"] for i in compact} == {i["name"] for i in full}

    tools_text = json.dumps(compact, ensure_ascii=False)
    assert len(tools_text) < 5000, "tools 表变长会挤掉 assistant 目标，体检会直接 block"


def test_v2_rows_reuse_the_exact_same_tools_table():
    rows = _rows(V2)
    tables = {r["conversations"][0]["tools"] for r in rows}
    assert len(tables) == 1, "所有样本必须用同一份工具契约，否则训练/推理不一致"
    assert "parameters" not in tables.pop(), "v2 数据集不能混入完整 schema"
