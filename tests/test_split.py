"""数据切分：确定性、分层比例、小意图保护、两侧无交集。"""

from __future__ import annotations

import pytest

from core.build.split import split_rows
from core.data import conversation_key

from .fixtures import make_row


def _rows(per_label: dict[str, int]) -> list[dict]:
    rows: list[dict] = []
    for label, count in per_label.items():
        for i in range(count):
            rows.append(make_row(f"{label} 的第 {i} 句话", label, {"path": f"f{i}.txt"}))
    return rows


def test_split_is_deterministic():
    rows = _rows({"file_read": 20, "file_list": 20, "run_shell": 20})
    first_train, first_holdout = split_rows(rows, ratio=0.1, seed=42)
    second_train, second_holdout = split_rows(list(rows), ratio=0.1, seed=42)
    assert [r["conversations"] for r in first_train] == [r["conversations"] for r in second_train]
    assert [r["conversations"] for r in first_holdout] == [r["conversations"] for r in second_holdout]


def test_split_is_stratified_and_disjoint():
    rows = _rows({"file_read": 30, "file_list": 10, "run_shell": 20})
    train, holdout = split_rows(rows, ratio=0.2, seed=7)

    assert len(train) + len(holdout) == len(rows)
    train_keys = [conversation_key(r["conversations"]) for r in train]
    holdout_keys = [conversation_key(r["conversations"]) for r in holdout]
    assert not set(train_keys) & set(holdout_keys)

    # 分层：各意图都按 20% 切（向下取整），且不超过上限
    for label, count in {"file_read": 30, "file_list": 10, "run_shell": 20}.items():
        got = sum(1 for r in holdout if r["conversations"][-1]["tool_calls"][0]["function"]["name"] == label)
        assert got == int(count * 0.2)


def test_small_intent_is_kept_in_train():
    rows = _rows({"file_read": 30, "rare": 3})
    train, holdout = split_rows(rows, ratio=0.3, seed=1, min_train_per_intent=4)
    labels = [r["conversations"][-1]["tool_calls"][0]["function"]["name"] for r in holdout]
    assert "rare" not in labels
    assert labels.count("file_read") == 9


def test_ratio_zero_disables_split():
    rows = _rows({"file_read": 20})
    train, holdout = split_rows(rows, ratio=0.0)
    assert len(train) == 20 and holdout == []


def test_min_train_per_intent_caps_holdout():
    rows = _rows({"file_read": 5})
    train, holdout = split_rows(rows, ratio=0.5, seed=3, min_train_per_intent=4)
    assert len(train) == 4 and len(holdout) == 1


def test_empty_dataset():
    assert split_rows([], ratio=0.1) == ([], [])


@pytest.mark.parametrize("ratio", [0.1, 0.2, 0.5])
def test_train_never_empty(ratio):
    rows = _rows({"a": 6, "b": 6})
    train, _holdout = split_rows(rows, ratio=ratio, seed=9)
    assert train


def test_small_intents_still_get_holdout_coverage():
    """51 类 × 3~17 条的真实分布：每个可切分的类都必须进留出集，且每类 ≥ 1 条。"""
    per_label = {f"tool_{i}": count for i, count in enumerate([3, 4, 5, 8, 10, 17] * 8)}
    rows = _rows(per_label)
    train, holdout = split_rows(rows, ratio=0.1, seed=42)

    def labels(items):
        return [r["conversations"][-1]["tool_calls"][0]["function"]["name"] for r in items]

    assert len(train) + len(holdout) == len(rows)
    assert set(labels(holdout)) == set(per_label), "长尾意图不能被整类排除在留出集外"
    assert len(holdout) > len(per_label), "每类至少应切出 1 条，而不是只有大类各 1 条"
    assert min(sum(1 for x in labels(train) if x == name) for name in per_label) >= 2
