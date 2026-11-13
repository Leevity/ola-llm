"""子进程取消与状态机：取消要真的杀掉进程树，状态流转不允许越级。"""

from __future__ import annotations

import os
import sys
import time

import pytest

from core import runs
from core.services import HealthBlocked, ProcessRunner, RunConflict
from core.spec import BaseRef, EngineRef, HyperParams, HealthReport, RunSpec


def test_process_runner_cancels_process_tree(tmp_path):
    runner = ProcessRunner()
    result = {}

    def work():
        result["value"] = runner.run(
            [sys.executable, "-c", "import time; time.sleep(60)"],
            timeout=30,
        )

    import threading

    thread = threading.Thread(target=work)
    thread.start()
    time.sleep(1.2)
    started = time.time()
    runner.cancel()
    thread.join(timeout=20)

    assert not thread.is_alive(), "取消后线程必须退出"
    assert time.time() - started < 15
    assert result["value"].cancelled is True
    assert result["value"].code != 0


def test_process_runner_reads_json_events(tmp_path):
    from pathlib import Path

    script = Path(tmp_path) / "emit.py"
    script.write_text(
        "import json\nfor i in (1, 2, 3):\n    print(json.dumps({'t': 'step', 'step': i}), flush=True)\nprint('plain text log')\n",
        encoding="utf-8",
    )
    events, logs = [], []
    result = ProcessRunner().run(
        [sys.executable, str(script)],
        on_event=events.append,
        on_log=logs.append,
    )
    assert result.code == 0
    assert [e["step"] for e in events] == [1, 2, 3]
    assert "plain text log" in logs


def _spec(tmp_path, status="preparing") -> RunSpec:
    base = tmp_path / "b.pth"
    base.write_bytes(b"w")
    return RunSpec(
        run_id="20260101-0000-zzzz",
        task_id="demo",
        status=status,
        base=BaseRef(name="b", path=str(base), format="minimind_pth"),
        engine=EngineRef(name="minimind"),
        hyperparams=HyperParams(),
    )


def test_legal_transitions(tmp_path, monkeypatch):
    monkeypatch.setenv("MINIMIND_STUDIO_HOME", str(tmp_path / "home"))
    from core import paths

    paths.ensure_layout()
    spec = runs.create.__wrapped__ if hasattr(runs.create, "__wrapped__") else None  # noqa: F841
    spec = _spec(tmp_path)
    spec.save()
    runs.set_status(spec, "preparing")
    runs.set_status(spec, "training")
    runs.set_status(spec, "evaluating")
    runs.set_status(spec, "done")
    assert runs.load(spec.run_id).status == "done"

    with pytest.raises(ValueError):
        runs.set_status(spec, "training")  # done → training 非法


def test_health_blocked_and_conflict_carry_payload():
    report = HealthReport(verdict="block")
    exc = HealthBlocked(report)
    assert exc.report.verdict == "block"

    conflict = RunConflict("abc")
    assert conflict.run_id == "abc"


def test_studio_home_tilde_is_not_user_home(tmp_path, monkeypatch):
    """``~/`` 在 run.yaml 里指 Studio HOME，不是 Windows 用户目录。"""
    from core import paths

    home = tmp_path / "home"
    monkeypatch.setenv("MINIMIND_STUDIO_HOME", str(home))
    paths.ensure_layout()

    assert paths.expand_home("~/exports/native/x.pth") == home / "exports" / "native" / "x.pth"

    base = BaseRef(name="b", path="~/exports/native/x.pth", format="minimind_pth")
    assert base.resolved_path() == home / "exports" / "native" / "x.pth"


def test_delete_refuses_running(tmp_path, monkeypatch):
    monkeypatch.setenv("MINIMIND_STUDIO_HOME", str(tmp_path / "home"))
    from core import paths

    paths.ensure_layout()
    spec = _spec(tmp_path, status="training")
    spec.save()
    with pytest.raises(PermissionError):
        runs.delete(spec.run_id)
    assert (spec.dir() / "run.yaml").exists()
