"""错例回灌：只回灌留出/泛化错例，去重，note 可读。"""

from __future__ import annotations

import json

import pytest

from core import paths
from core.build import mistakes, review
from core.data import to_disk_row, write_jsonl
from core.spec import BaseRef, EngineRef, HyperParams, RunSpec

from .fixtures import make_row, make_task


@pytest.fixture()
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("MINIMIND_STUDIO_HOME", str(tmp_path / "home"))
    paths.ensure_layout()
    return tmp_path / "home"


def _run_for(task, rows_train, rows_holdout, rows_general, raw_rows) -> RunSpec:
    spec = RunSpec(
        run_id="20260101-0000-mist",
        task_id=task.id,
        status="done",
        base=BaseRef(name="m", path="m.pth", sha256="abc", format="minimind_pth"),
        engine=EngineRef(name="minimind"),
        hyperparams=HyperParams(epochs=3),
    )
    spec.dir().mkdir(parents=True, exist_ok=True)
    write_jsonl(spec.dir() / "dataset.jsonl", (to_disk_row(r["conversations"]) for r in rows_train))
    write_jsonl(spec.dir() / "holdout.jsonl", (to_disk_row(r["conversations"]) for r in rows_holdout))
    write_jsonl(spec.dir() / "generalization.jsonl", (to_disk_row(r["conversations"]) for r in rows_general))
    with open(spec.dir() / "eval_raw.jsonl", "w", encoding="utf-8") as fh:
        for item in raw_rows:
            fh.write(json.dumps(item, ensure_ascii=False) + "\n")
    spec.save()
    return spec


def _raw(kind: str, file: str, row: int, text: str, gt: str, pred: str | None, gt_args=None) -> dict:
    return {
        "kind": kind,
        "origin": {"file": file, "row": row},
        "text": text,
        "gt": {"name": gt, "arguments": gt_args or {}},
        "gtName": gt,
        "pred": {"name": pred, "arguments": gt_args or {}} if pred else None,
        "raw": "<tool_call>{}</tool_call>",
    }


def test_only_holdout_and_generalization_mistakes(home):
    task = make_task(home)
    train = [make_row("读取 a.ts", "file_read", {"path": "a.ts"})]
    holdout = [make_row("麻烦看一下 b.ts", "file_read", {"path": "b.ts"})]
    general = [make_row("劳驾读 c.ts 呢", "file_read", {"path": "c.ts"})]
    raw = [
        _raw("backtest", "dataset.jsonl", 0, "读取 a.ts", "file_read", "file_list"),
        _raw("holdout", "holdout.jsonl", 0, "麻烦看一下 b.ts", "file_read", "file_list"),
        # 意图对、参数也对 → 不算错例
        _raw("generalization", "generalization.jsonl", 0, "劳驾读 c.ts 呢", "file_read", "file_read", {"path": "c.ts"}),
    ]
    spec = _run_for(task, train, holdout, general, raw)

    rows, notes, skipped = mistakes.collect_mistakes(spec, task)
    assert skipped == 1  # backtest 错例只计数，不回灌
    assert len(rows) == 1
    assert notes[0]["kind"] == "holdout"
    assert notes[0]["gt"] == "file_read"
    assert notes[0]["pred"] == "file_list"


def test_param_only_mistake_is_collected(home):
    task = make_task(home)
    train = [make_row("读取 a.ts", "file_read", {"path": "a.ts"})]
    holdout = [make_row("麻烦看一下 b.ts", "file_read", {"path": "b.ts"})]
    raw = [
        {
            "kind": "holdout",
            "origin": {"file": "holdout.jsonl", "row": 0},
            "text": "麻烦看一下 b.ts",
            "gt": {"name": "file_read", "arguments": {"path": "b.ts"}},
            "gtName": "file_read",
            "pred": {"name": "file_read", "arguments": {"path": "wrong.ts"}},
            "raw": "",
        }
    ]
    spec = _run_for(task, train, holdout, [], raw)
    rows, notes, _ = mistakes.collect_mistakes(spec, task)
    assert len(rows) == 1
    assert "wrong.ts" in notes[0]["pred"]


def test_requeue_is_idempotent(home):
    task = make_task(home)
    train = [make_row("读取 a.ts", "file_read", {"path": "a.ts"})]
    holdout = [make_row("麻烦看一下 b.ts", "file_read", {"path": "b.ts"})]
    general = [make_row("劳驾读 c.ts 呢", "file_read", {"path": "c.ts"})]
    raw = [
        _raw("holdout", "holdout.jsonl", 0, "麻烦看一下 b.ts", "file_read", "file_list"),
        _raw("generalization", "generalization.jsonl", 0, "劳驾读 c.ts 呢", "file_read", "run_shell"),
    ]
    spec = _run_for(task, train, holdout, general, raw)
    write_jsonl(task.dir() / "dataset.jsonl", (to_disk_row(r["conversations"]) for r in train))

    first = mistakes.requeue_mistakes(task, spec)
    assert first["added"] == 2

    second = mistakes.requeue_mistakes(task, spec)
    assert second["added"] == 0
    assert second["skipped_dup"] == 2

    items = review.load_queue(task)
    assert all(i.source == "eval" for i in items)
    assert any("应为" in i.note for i in items)


def test_requeue_skips_text_already_in_dataset(home):
    """训练集里已有的句子不回灌（回灌没有意义，还会污染审核队列）。"""
    task = make_task(home)
    train = [make_row("麻烦看一下 b.ts", "file_list", {"path": "b.ts"})]
    holdout = [make_row("麻烦看一下 b.ts", "file_read", {"path": "b.ts"})]
    raw = [_raw("holdout", "holdout.jsonl", 0, "麻烦看一下 b.ts", "file_read", "file_list")]
    spec = _run_for(task, train, holdout, [], raw)
    write_jsonl(task.dir() / "dataset.jsonl", (to_disk_row(r["conversations"]) for r in train))

    result = mistakes.requeue_mistakes(task, spec)
    assert result["added"] == 0
    assert result["skipped_dup"] == 1


def test_requeue_writes_note_with_gt_and_pred(home):
    task = make_task(home)
    holdout = [make_row("麻烦看一下 b.ts", "file_read", {"path": "b.ts"})]
    raw = [_raw("holdout", "holdout.jsonl", 0, "麻烦看一下 b.ts", "file_read", "run_shell", {"command": "ls"})]
    spec = _run_for(task, [], holdout, [], raw)

    result = mistakes.requeue_mistakes(task, spec)
    assert result["added"] == 1
    item = review.load_queue(task)[0]
    assert item.note.startswith("holdout: 应为 file_read")
    assert "run_shell" in item.note
    assert item.arguments == {"path": "b.ts"}


def test_origin_missing_is_skipped(home):
    task = make_task(home)
    holdout = [make_row("麻烦看一下 b.ts", "file_read", {"path": "b.ts"})]
    raw = [
        {
            "kind": "holdout",
            "text": "麻烦看一下 b.ts",
            "gt": {"name": "file_read", "arguments": {}},
            "gtName": "file_read",
            "pred": None,
            "raw": "",
        }
    ]
    spec = _run_for(task, [], holdout, [], raw)
    rows, _, _ = mistakes.collect_mistakes(spec, task)
    assert rows == []  # 没有 origin 无从定位 gold 行，跳过而不是乱猜


def test_mistake_summary(home):
    task = make_task(home)
    holdout = [make_row("麻烦看一下 b.ts", "file_read", {"path": "b.ts"})]
    raw = [_raw("holdout", "holdout.jsonl", 0, "麻烦看一下 b.ts", "file_read", "file_list")]
    spec = _run_for(task, [], holdout, [], raw)
    summary = mistakes.mistake_summary(spec, task)
    assert summary["available"] == 1
