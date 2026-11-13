"""排队、作业落盘、临时目录回收：Phase D 的回归测试。

这些都是「进程重启后行为会不会变」的问题，所以每个断言都尽量落到磁盘上的状态，
而不是内存里的字典。
"""

from __future__ import annotations

import json
import time

import pytest

from core import paths, runs as runs_pkg
from core.publish import jobs as jobs_pkg
from core.spec import BaseRef, EngineRef, HyperParams, RunSpec


@pytest.fixture()
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("MINIMIND_STUDIO_HOME", str(tmp_path / "home"))
    paths.ensure_layout()
    return tmp_path / "home"


def _spec(run_id: str = "20260101-0000-qqqq", status: str = "queued", task_id: str = "demo") -> RunSpec:
    spec = RunSpec(
        run_id=run_id,
        task_id=task_id,
        status=status,
        base=BaseRef(name="b", path="b.pth", format="minimind_pth"),
        engine=EngineRef(name="minimind"),
        hyperparams=HyperParams(),
    )
    spec.dir().mkdir(parents=True, exist_ok=True)
    spec.save()
    (spec.dir() / "dataset.jsonl").write_text("{}\n{}\n", encoding="utf-8")
    return spec


# --------------------------------------------------------------------------- #
# 排队
# --------------------------------------------------------------------------- #
def test_queue_positions_from_disk(home):
    from core.config import StudioConfig
    from server.db import Index
    from server.events import EventBus
    from server.jobs import JobManager

    a = _spec("20260101-0000-aaaa")
    b = _spec("20260101-0000-bbbb")
    index = Index()
    manager = JobManager(StudioConfig(), index, EventBus())

    manager._queue = [a.run_id, b.run_id]
    queue = manager.queue()
    assert [item["runId"] for item in queue] == [a.run_id, b.run_id]
    assert [item["position"] for item in queue] == [1, 2]
    assert manager.position(b.run_id) == 2
    assert manager.position("nope") is None


def test_cancel_queued_run_marks_cancelled(home):
    from core.config import StudioConfig
    from server.db import Index
    from server.events import EventBus
    from server.jobs import JobManager

    spec = _spec()
    manager = JobManager(StudioConfig(), Index(), EventBus())
    manager._queue = [spec.run_id]

    result = manager.cancel(spec.run_id)

    assert result["wasQueued"] is True
    assert runs_pkg.load(spec.run_id).status == "cancelled"
    assert manager.queue() == []


def test_cancel_unknown_run_raises(home):
    from core.config import StudioConfig
    from server.db import Index
    from server.events import EventBus
    from server.jobs import JobManager

    manager = JobManager(StudioConfig(), Index(), EventBus())
    with pytest.raises(KeyError):
        manager.cancel("nope")


def test_recover_keeps_queued_and_fails_running(home):
    from core.config import StudioConfig
    from server.db import Index
    from server.events import EventBus
    from server.jobs import JobManager

    queued = _spec("20260101-0000-q1")
    running = _spec("20260101-0000-r1", status="training")
    manager = JobManager(StudioConfig(), Index(), EventBus())

    manager.recover()

    assert runs_pkg.load(queued.run_id).status == "queued"
    assert [item["runId"] for item in manager.queue()] == [queued.run_id]
    failed = runs_pkg.load(running.run_id)
    assert failed.status == "failed"
    assert failed.error["code"] == "INTERRUPTED"


def test_recover_pumps_queue_when_loop_is_ready(home, monkeypatch):
    """回归：服务重启时只有排队 run 的情况下，队列以前会永久僵死。"""
    from core.config import StudioConfig
    from server.db import Index
    from server.events import EventBus
    from server.jobs import JobManager

    spec = _spec("20260101-0000-pump")
    manager = JobManager(StudioConfig(), Index(), EventBus())
    manager._loop = object()  # 模拟 lifespan 已调用 start()
    started: list[str] = []
    monkeypatch.setattr("server.jobs.tasks_pkg.get", lambda tid: object())
    monkeypatch.setattr(manager, "_start", lambda rid, task, resume=False: started.append(rid))

    manager.recover()
    assert started == [spec.run_id], "恢复出来的队列必须有人拉起"


def test_max_queue_raises_queue_full(home):
    from core.config import StudioConfig
    from server.db import Index
    from server.events import EventBus
    from server.jobs import JobManager, QueueFull

    manager = JobManager(StudioConfig(max_queue=0), Index(), EventBus())
    spec = _spec("20260101-0000-full")
    manager._queue = ["someone-else"]

    with pytest.raises(QueueFull):
        manager._enqueue(spec.run_id, None, resume=False)  # type: ignore[arg-type]
    assert runs_pkg.load(spec.run_id).status == "failed"
    assert runs_pkg.load(spec.run_id).error["code"] == "QUEUE_FULL"


# --------------------------------------------------------------------------- #
# 作业落盘
# --------------------------------------------------------------------------- #
def test_jobs_roundtrip_on_disk(home):
    job = jobs_pkg.start_job(kind="publish", run_id="r1", target="huggingface", repo="a/b")
    assert jobs_pkg.jobs_path().exists()

    loaded = jobs_pkg.get_job(job["jobId"])
    assert loaded is not None and loaded["state"] == "running"
    assert loaded["kind"] == "publish"

    # 模拟进程重启：没有内存状态，只有磁盘
    jobs_pkg.finish_job(job["jobId"], state="done", url="https://x")
    again = jobs_pkg.get_job(job["jobId"])
    assert again["state"] == "done"
    assert again["url"] == "https://x"
    assert again["endedAt"] is not None


def test_job_listing_filters(home):
    a = jobs_pkg.start_job(kind="export", run_id="r1", formats=["lora"])
    b = jobs_pkg.start_job(kind="publish", run_id="r2", target="modelscope", repo="c/d")

    assert [j["jobId"] for j in jobs_pkg.list_jobs(run_id="r1")] == [a["jobId"]]
    assert [j["jobId"] for j in jobs_pkg.list_jobs(kind="publish")] == [b["jobId"]]


def test_cancelled_job_is_not_resurrected(home):
    job = jobs_pkg.start_job(kind="publish", run_id="r1", target="huggingface", repo="a/b")
    jobs_pkg.cancel_job(job["jobId"])
    # 晚到的回调把状态改回 done —— 必须被忽略
    jobs_pkg.finish_job(job["jobId"], state="done")

    assert jobs_pkg.get_job(job["jobId"])["state"] == "cancelled"
    assert jobs_pkg.is_cancelled(job["jobId"]) is True


def test_corrupt_jobs_file_is_tolerated(home):
    jobs_pkg.jobs_path().parent.mkdir(parents=True, exist_ok=True)
    jobs_pkg.jobs_path().write_text("{not json", encoding="utf-8")
    assert jobs_pkg.load_jobs() == []


def test_should_stop_aborts_publish_before_upload(home, monkeypatch):
    """取消后不该继续传下一个文件。"""
    from core.publish import huggingface

    calls: list[str] = []

    class FakeApi:
        def __init__(self, token=None):
            pass

        def create_repo(self, **kwargs):
            calls.append("create_repo")

        def list_repo_tree(self, **kwargs):
            return []

        def upload_file(self, **kwargs):
            calls.append(kwargs["path_in_repo"])

    import sys
    import types

    fake = types.ModuleType("huggingface_hub")
    fake.HfApi = FakeApi  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake)

    root = paths.home() / "run"
    (root / "exports").mkdir(parents=True, exist_ok=True)
    (root / "exports" / "manifest.json").write_text("{}", encoding="utf-8")
    (root / "lora.pth").write_bytes(b"x")

    manifest = {"name": "t", "files": [{"path": "lora.pth", "bytes": 1}]}
    with pytest.raises(RuntimeError):
        huggingface.upload(manifest, root, "a/b", "tok", should_stop=lambda: True)

    assert "lora.pth" not in calls


# --------------------------------------------------------------------------- #
# 临时目录回收
# --------------------------------------------------------------------------- #
def test_gc_removes_only_stale_adhoc(home):
    from core.maintenance import gc_adhoc

    stale = paths.tasks_dir() / "adhoc-aaaa"
    fresh = paths.tasks_dir() / "adhoc-bbbb"
    real = paths.tasks_dir() / "adhoc-cccc"
    for folder in (stale, fresh, real):
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "tools.json").write_text("[]", encoding="utf-8")

    old = time.time() - 30 * 86400
    import os

    os.utime(stale, (old, old))
    os.utime(real, (old, old))
    paths.task_yaml(real.name).write_text("id: adhoc-cccc\n", encoding="utf-8")

    result = gc_adhoc(max_age_days=7)

    assert result["removed"] == 1
    assert not stale.exists()
    assert fresh.exists()
    assert real.exists()


def test_gc_dry_run_keeps_dirs(home):
    from core.maintenance import gc_adhoc

    folder = paths.tasks_dir() / "adhoc-dddd"
    folder.mkdir(parents=True, exist_ok=True)
    old = time.time() - 30 * 86400
    import os

    os.utime(folder, (old, old))

    result = gc_adhoc(max_age_days=7, dry_run=True)
    assert result["removed"] == 1
    assert folder.exists()


def test_gc_skips_dirs_referenced_by_runs(home):
    from core.maintenance import gc_adhoc

    folder = paths.tasks_dir() / "adhoc-eeee"
    folder.mkdir(parents=True, exist_ok=True)
    old = time.time() - 30 * 86400
    import os

    os.utime(folder, (old, old))
    _spec("20260101-0000-eeee", status="done", task_id="adhoc-eeee")

    result = gc_adhoc(max_age_days=7)
    assert result["removed"] == 0
    assert folder.exists()
