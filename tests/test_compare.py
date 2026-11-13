"""run 对比：并集逐意图表、缺失侧为 null、训练条件差异必须被标出来。"""

from __future__ import annotations

import pytest

from core import paths
from core.compare import compare, env_diff, format_text
from core.spec import (
    BaseRef,
    ConfusionRow,
    EngineRef,
    EvalReport,
    HyperParams,
    PerIntent,
    RunSpec,
)


@pytest.fixture()
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("MINIMIND_STUDIO_HOME", str(tmp_path / "home"))
    paths.ensure_layout()
    return tmp_path / "home"


def _run(run_id: str, **overrides) -> RunSpec:
    payload = {
        "run_id": run_id,
        "task_id": "demo-router",
        "status": "done",
        "base": BaseRef(name="m", path="m.pth", sha256="a" * 64, format="minimind_pth"),
        "engine": EngineRef(name="minimind"),
        "hyperparams": HyperParams(epochs=3),
    }
    payload.update(overrides)
    spec = RunSpec(**payload)
    spec.dir().mkdir(parents=True, exist_ok=True)
    spec.save()
    return spec


def _report(run_id: str, overall: dict, per: list[tuple[str, int, int]], confusion=()) -> EvalReport:
    return EvalReport(
        run_id=run_id,
        split_version=1,
        overall=overall,
        per_intent=[
            PerIntent(intent=i, total=t, correct=c, accuracy=round(c / t, 4) if t else 0.0)
            for i, t, c in per
        ],
        confusion=[ConfusionRow(gt=g, pred=p, count=c) for g, p, c in confusion],
        splits={"train": 10, "holdout": 2, "generalization": 4},
    )


def _write(report: EvalReport) -> None:
    from core.runs import write_eval

    write_eval(report.run_id, report)


def test_metrics_delta_and_union_per_intent(home):
    a = _run("20260101-0000-aaaa")
    b = _run("20260102-0000-bbbb")
    _write(_report(a.run_id, {"intent_accuracy": 0.6, "param_exact": 0.5, "parse_failure": 0.0},
                   [("file_read", 10, 8), ("run_shell", 5, 1)]))
    _write(_report(b.run_id, {"intent_accuracy": 0.9, "param_exact": 0.7, "parse_failure": 0.0},
                   [("file_read", 10, 9), ("file_list", 4, 4)]))

    result = compare(a, b)

    assert result["metrics"]["intent_accuracy"] == {"a": 0.6, "b": 0.9, "delta": 0.3}
    rows = {row["intent"]: row for row in result["perIntent"]}
    assert set(rows) == {"file_read", "run_shell", "file_list"}
    assert rows["run_shell"]["b"] is None
    assert rows["run_shell"]["delta"] is None
    assert rows["file_list"]["a"] is None
    assert rows["file_read"]["delta"] == pytest.approx(0.1)


def test_env_diff_flags_changed_conditions(home):
    a = _run("20260101-0000-aaaa")
    b = _run(
        "20260102-0000-bbbb",
        hyperparams=HyperParams(epochs=3, lora_rank=32),
        engine=EngineRef(name="hf_peft"),
    )

    diffs = env_diff(a, b)
    fields = {d["field"] for d in diffs}
    assert "hyperparams.lora_rank" in fields
    assert "engine" in fields
    assert "hyperparams.epochs" not in fields
    assert compare(a, b)["comparable"] is False


def test_same_conditions_are_comparable(home):
    a = _run("20260101-0000-aaaa")
    b = _run("20260102-0000-bbbb")
    _write(_report(a.run_id, {"intent_accuracy": 0.5}, []))
    _write(_report(b.run_id, {"intent_accuracy": 0.5}, []))

    result = compare(a, b)
    assert result["comparable"] is True
    assert result["envDiff"] == []
    assert result["metrics"]["intent_accuracy"]["delta"] == 0.0


def test_confusion_delta_sign_and_text_table(home):
    a = _run("20260101-0000-aaaa")
    b = _run("20260102-0000-bbbb")
    _write(_report(a.run_id, {"intent_accuracy": 0.5}, [], [("file_read", "file_list", 4)]))
    _write(_report(b.run_id, {"intent_accuracy": 0.9}, [], [("file_read", "file_list", 1)]))

    result = compare(a, b)
    row = next(r for r in result["confusion"] if r["pair"] == "file_read → file_list")
    assert row == {"pair": "file_read → file_list", "a": 4, "b": 1, "delta": -3}

    text = format_text(result)
    assert "file_read → file_list" not in text  # 表格只列 metrics / perIntent / 拆分
    assert "intent_accuracy" in text
    assert "holdout" in text


def test_missing_eval_report_degrades_to_empty(home):
    a = _run("20260101-0000-aaaa")
    b = _run("20260102-0000-bbbb")
    result = compare(a, b)
    assert result["a"]["splitVersion"] == 0
    assert result["metrics"]["intent_accuracy"] == {"a": None, "b": None, "delta": None}
    assert result["splits"]["holdout"]["a"]["total"] == 0
