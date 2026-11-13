"""三段评测：backtest / holdout / generalization 分别计分，门禁各自独立。"""

from __future__ import annotations

import json

from core.eval import SPLIT_VERSION, aggregate
from core.spec import BaseRef, EngineRef, EvalParams, HealthReport, HyperParams, RunSpec, TaskSpec

from .fixtures import TOOLS, make_task


def _run() -> RunSpec:
    return RunSpec(
        run_id="20260101-0000-test",
        task_id="demo-router",
        status="done",
        base=BaseRef(name="m", path="m.pth", sha256="abc", format="minimind_pth"),
        engine=EngineRef(name="minimind"),
        hyperparams=HyperParams(epochs=3),
        eval=EvalParams(temperature=0.0),
    )


def _raw(kind: str, gt: str, pred: str | None, gt_args: dict | None = None, text: str = "t") -> dict:
    return {
        "kind": kind,
        "origin": {"file": "holdout.jsonl" if kind != "backtest" else "dataset.jsonl", "row": 0},
        "text": text,
        "gt": {"name": gt, "arguments": gt_args or {}},
        "gtName": gt,
        "pred": {"name": pred, "arguments": gt_args or {}} if pred else None,
        "raw": "",
    }


def _task(tmp_path, monkeypatch) -> TaskSpec:
    monkeypatch.setenv("MINIMIND_STUDIO_HOME", str(tmp_path / "home"))
    from core import paths

    paths.ensure_layout()
    return make_task(tmp_path)


def test_three_splits_scored_separately(tmp_path, monkeypatch):
    task = _task(tmp_path, monkeypatch)
    backtest = [_raw("backtest", "file_read", "file_read"), _raw("backtest", "file_list", "file_read")]
    holdout = [_raw("holdout", "run_shell", "file_list"), _raw("holdout", "run_shell", "run_shell")]
    general = [_raw("generalization", "file_read", "file_read")]

    report = aggregate(backtest, _run(), task, general, holdout)

    assert report.splits == {"train": 2, "holdout": 2, "generalization": 1}
    assert report.split_version == SPLIT_VERSION
    assert report.mode == "backtest+holdout+generalization"
    assert report.evaluated_segments == ["backtest", "holdout", "generalization"]
    assert report.overall["intent_accuracy"] == 0.5
    assert report.holdout.total == 2 and report.holdout.correct == 1
    assert report.generalization.total == 1 and report.generalization.accuracy == 1.0
    # 回测/泛化再好也不能掩盖留出集不达标：发布门禁必须失败
    assert report.release_gate.passed is False
    assert any(x.startswith("holdout:") for x in report.release_gate.failed)


def test_gate_covers_backtest_only_and_holdout_gate_is_separate(tmp_path, monkeypatch):
    task = _task(tmp_path, monkeypatch)
    # 回测全对 → gate 通过；留出集全错 → holdout_gate 不通过
    backtest = [_raw("backtest", "file_read", "file_read", {"path": "a.ts"}) for _ in range(4)]
    holdout = [_raw("holdout", "file_read", "file_list", {"path": "a.ts"}) for _ in range(4)]

    report = aggregate(backtest, _run(), task, [], holdout)
    assert report.gate.passed is True
    assert report.holdout_gate.passed is False
    assert "intent_accuracy" in report.holdout_gate.failed
    # 旧口径会把这次判成「可发布」；新口径必须因为泛化集缺失直接拦下
    assert report.release_gate.passed is False
    assert "missing:generalization" in report.release_gate.failed
    assert report.mode == "backtest+holdout"


def test_param_errors_land_in_misclassified(tmp_path, monkeypatch):
    task = _task(tmp_path, monkeypatch)
    backtest = [
        _raw("backtest", "file_read", "file_read", {"path": "a.ts"}),
        _raw("backtest", "file_read", "file_read", {"path": "a.ts"}),
    ]
    # 第二行参数不同：意图对但参数错，必须进错例
    backtest[1]["pred"]["arguments"] = {"path": "b.ts"}

    report = aggregate(backtest, _run(), task)
    assert len(report.misclassified) == 1
    assert "b.ts" in report.misclassified[0].pred
    assert report.overall["intent_accuracy"] == 1.0
    assert report.overall["param_exact"] == 0.5


def test_holdout_empty_when_dataset_too_small(tmp_path, monkeypatch):
    task = _task(tmp_path, monkeypatch)
    report = aggregate([_raw("backtest", "file_read", "file_read")], _run(), task, [], [])
    assert report.holdout.total == 0
    assert report.holdout_gate.passed is False  # 没有样本 → 不能算「通过」


def test_release_gate_passes_only_when_both_segments_clear(tmp_path, monkeypatch):
    task = _task(tmp_path, monkeypatch)
    backtest = [_raw("backtest", "file_read", "file_read", {"path": "a.ts"}) for _ in range(4)]
    holdout = [_raw("holdout", "file_read", "file_read", {"path": "a.ts"}) for _ in range(4)]
    general = [_raw("generalization", "file_read", "file_read", {"path": "a.ts"}) for _ in range(4)]

    report = aggregate(backtest, _run(), task, general, holdout)
    assert report.release_gate.passed is True
    assert report.release_gate.failed == []


def test_legacy_report_without_new_fields_loads():
    legacy = {
        "run_id": "old",
        "mode": "backtest+generalization",
        "overall": {"intent_accuracy": 0.93},
        "generalization": {"total": 5, "correct": 4, "accuracy": 0.8},
    }
    from core.spec import EvalReport

    report = EvalReport.model_validate(legacy)
    assert report.split_version == 0
    assert report.holdout.total == 0
    assert report.splits == {}
    assert report.overall["intent_accuracy"] == 0.93


def test_empty_report_shape():
    task = make_task.__wrapped__ if hasattr(make_task, "__wrapped__") else None  # noqa: F841
    report = aggregate([], _run(), None)
    assert report.overall["parse_failure"] == 1.0
    assert report.split_version == SPLIT_VERSION
    assert report.release_gate.passed is False
    json.dumps(report.model_dump(mode="json"))


def test_eval_runner_job_shape_covers_three_splits(tmp_path):
    """runner 的作业元组必须是 4 元组，且 holdout / generalization 都带上来源行号。"""
    from core.engines.minimind_eval_runner import _plan_jobs
    from core.data import to_disk_row, write_jsonl

    row = {"conversations": [{"role": "user", "content": "hi"}]}
    for name, count in (("dataset.jsonl", 2), ("holdout.jsonl", 1), ("generalization.jsonl", 3)):
        write_jsonl(tmp_path / name, (to_disk_row(row["conversations"]) for _ in range(count)))

    jobs, splits = _plan_jobs(str(tmp_path), {"dataset": {"file": "dataset.jsonl"}})

    assert splits == {"train": 2, "holdout": 1, "generalization": 3}
    assert len(jobs) == 6
    assert all(len(job) == 4 for job in jobs)
    assert [job[0] for job in jobs] == ["backtest"] * 2 + ["holdout"] + ["generalization"] * 3
    # 行号是该文件内的下标，错例回灌靠它回查 gold 行
    assert [job[2] for job in jobs if job[0] == "generalization"] == [0, 1, 2]
    assert {job[1] for job in jobs} == {"dataset.jsonl", "holdout.jsonl", "generalization.jsonl"}


def test_eval_runner_missing_files_yield_empty_splits(tmp_path):
    from core.data import to_disk_row, write_jsonl
    from core.engines.minimind_eval_runner import _plan_jobs

    write_jsonl(tmp_path / "dataset.jsonl", [to_disk_row([{"role": "user", "content": "hi"}])])
    jobs, splits = _plan_jobs(str(tmp_path), {"dataset": {"file": "dataset.jsonl"}})

    assert len(jobs) == 1 and splits["holdout"] == 0 and splits["generalization"] == 0
