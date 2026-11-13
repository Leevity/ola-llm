"""新增接口的契约测试：compare / infer / schema / mistakes / 作业 / GC。

和 ``test_api.py`` 用同一套临时 HOME；这里只验证「路由存在、错误码正确、响应结构对」，
真正的算法行为在 ``tests/`` 下的单元测试里。
"""

from __future__ import annotations

import json

import pytest
from fastapi.testclient import TestClient


@pytest.fixture()
def client(tmp_path, monkeypatch):
    home = tmp_path / "home"
    monkeypatch.setenv("MINIMIND_STUDIO_HOME", str(home))
    monkeypatch.setenv("MINIMIND_STUDIO_REPO", str(tmp_path / "minimind"))
    (tmp_path / "minimind" / "model").mkdir(parents=True)
    (tmp_path / "minimind" / "model" / "model_minimind.py").write_text("", encoding="utf-8")

    from core import paths

    paths.ensure_layout()
    (home / "config.yaml").write_text(
        "host: 127.0.0.1\nport: 8730\nmax_workers: 1\n"
        f"minimind_repo: {json.dumps(str(tmp_path / 'minimind'))}\n",
        encoding="utf-8",
    )

    from server.app import create_app

    app = create_app()
    with TestClient(app) as test_client:
        yield test_client


TOOLS = [
    {"type": "function", "function": {"name": "file_read", "description": "读取文件"}},
    {"type": "function", "function": {"name": "file_list", "description": "列出目录"}},
]


def _task(client, task_id: str = "demo") -> None:
    from core import paths

    folder = paths.task_dir(task_id)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "system.txt").write_text("你是路由器。\n", encoding="utf-8")
    (folder / "tools.json").write_text(json.dumps(TOOLS, ensure_ascii=False), encoding="utf-8")
    (folder / "catalog.md").write_text(
        "# file_read\n读取文件\nparams: path\nexamples:\n- 读 a.ts => {\"path\": \"a.ts\"}\n", encoding="utf-8"
    )
    client.post("/api/tasks", json={"yaml": f"id: {task_id}\nname: 演示\nbase: minimind-3\n"})


def _run(run_id: str, task_id: str = "demo", status: str = "done", **extra):
    from core import paths
    from core.spec import BaseRef, DatasetRef, EngineRef, HyperParams, RunSpec

    base = paths.home() / f"{run_id}-base.pth"
    base.write_bytes(b"w")
    spec = RunSpec(
        run_id=run_id,
        task_id=task_id,
        status=status,
        base=BaseRef(name="minimind-3", path=str(base), sha256="b" * 64, format="minimind_pth"),
        engine=EngineRef(name="minimind"),
        dataset=DatasetRef(sha256="d" * 64, rows=3),
        hyperparams=HyperParams(),
        **extra,
    )
    spec.dir().mkdir(parents=True, exist_ok=True)
    spec.save()
    return spec


def test_compare_route_is_not_shadowed_by_run_id(client):
    """``/runs/compare`` 必须注册在 ``/runs/{run_id}`` 之前，否则会被当成 run_id。"""
    from core import runs as runs_pkg
    from core.spec import ConfusionRow, EvalReport, PerIntent

    _task(client)
    _run("20260101-0000-aaaa")
    _run("20260102-0000-bbbb")
    runs_pkg.write_eval(
        "20260101-0000-aaaa",
        EvalReport(run_id="20260101-0000-aaaa", split_version=1, overall={"intent_accuracy": 0.5},
                   per_intent=[PerIntent(intent="file_read", total=4, correct=2, accuracy=0.5)],
                   confusion=[ConfusionRow(gt="file_read", pred="file_list", count=2)]),
    )
    runs_pkg.write_eval(
        "20260102-0000-bbbb",
        EvalReport(run_id="20260102-0000-bbbb", split_version=1, overall={"intent_accuracy": 0.75},
                   per_intent=[PerIntent(intent="file_read", total=4, correct=3, accuracy=0.75)]),
    )

    response = client.get("/api/runs/compare?a=20260101-0000-aaaa&b=20260102-0000-bbbb")
    assert response.status_code == 200, response.text
    data = response.json()["data"]
    assert data["comparable"] is True
    assert data["metrics"]["intent_accuracy"]["delta"] == pytest.approx(0.25)
    assert data["confusion"][0]["delta"] == -2


def test_compare_missing_run_is_404(client):
    assert client.get("/api/runs/compare?a=nope&b=also-nope").status_code == 404


def test_mistakes_endpoints(client):
    _task(client)
    spec = _run("20260101-0000-mmmm")

    summary = client.get(f"/api/runs/{spec.run_id}/mistakes")
    assert summary.status_code == 200
    assert summary.json()["data"]["available"] == 0

    requeue = client.post(f"/api/runs/{spec.run_id}/mistakes/requeue")
    assert requeue.status_code == 200
    assert requeue.json()["data"]["added"] == 0

    assert client.get("/api/runs/nope/mistakes").status_code == 404


def test_mistakes_requeue_requires_done(client):
    _task(client)
    _run("20260101-0000-pppp", status="failed")
    response = client.post("/api/runs/20260101-0000-pppp/mistakes/requeue")
    assert response.status_code == 409
    assert response.json()["code"] == "RUN_NOT_DONE"


def test_infer_guards(client, monkeypatch):
    _task(client)

    # 未完成 → 409
    _run("20260101-0000-iiii", status="training")
    response = client.post("/api/runs/20260101-0000-iiii/infer", json={"prompt": "hi"})
    assert response.status_code == 409
    assert response.json()["code"] == "RUN_NOT_DONE"

    # 空 prompt → 422 EMPTY_PROMPT（不落到 GPU）
    _run("20260101-0000-jjjj")
    empty = client.post("/api/runs/20260101-0000-jjjj/infer", json={"prompt": "   "})
    assert empty.status_code == 422
    assert empty.json()["code"] == "EMPTY_PROMPT"

    assert client.post("/api/runs/nope/infer", json={"prompt": "x"}).status_code == 404


def test_schema_endpoint(client):
    _task(client)
    from core import paths
    from core.data import to_disk_row, write_jsonl

    folder = paths.task_dir("demo")
    rows = [
        {
            "conversations": [
                {"role": "system", "content": "你是路由器。", "tools": TOOLS},
                {"role": "user", "content": "读 a.ts"},
                {"role": "assistant", "content": "", "tool_calls": [{"function": {"name": "file_read", "arguments": {"path": "a.ts"}}}]},
            ]
        },
        {
            "conversations": [
                {"role": "system", "content": "你是路由器。", "tools": TOOLS},
                {"role": "user", "content": "读 b.ts"},
                {"role": "assistant", "content": "", "tool_calls": [{"function": {"name": "file_read", "arguments": {"path": "b.ts"}}}]},
            ]
        },
    ]
    write_jsonl(folder / "dataset.jsonl", (to_disk_row(r["conversations"]) for r in rows))

    response = client.get("/api/tasks/demo/schema")
    assert response.status_code == 200, response.text
    data = response.json()["data"]
    names = {tool["name"] for tool in data["tools"]}
    assert {"file_read", "file_list"} <= names
    file_read = next(tool for tool in data["tools"] if tool["name"] == "file_read")
    assert file_read["hasParameters"] is False
    assert file_read["keys"] == ["path"]
    assert file_read["schema"]["required"] == ["path"]
    assert "file_read" in data["fragment"]

    assert client.get("/api/tasks/nope/schema").status_code == 404


def test_publish_jobs_are_persisted_and_cancellable(client):
    _run("20260101-0000-jjjj")
    from core.publish import jobs as jobs_pkg

    job = jobs_pkg.start_job(kind="publish", run_id="20260101-0000-jjjj", target="huggingface", repo="me/x")

    listing = client.get("/api/publish")
    assert listing.status_code == 200
    assert any(item["jobId"] == job["jobId"] for item in listing.json()["data"]["jobs"])

    filtered = client.get("/api/publish?runId=20260101-0000-jjjj")
    assert len(filtered.json()["data"]["jobs"]) == 1

    cancelled = client.post(f"/api/publish/{job['jobId']}/cancel")
    assert cancelled.status_code == 200
    assert jobs_pkg.get_job(job["jobId"])["state"] == "cancelled"

    # 已结束的作业再取消 → 409
    again = client.post(f"/api/publish/{job['jobId']}/cancel")
    assert again.status_code == 409
    assert client.post("/api/publish/unknown/cancel").status_code == 404


def test_maintenance_gc_endpoint(client):
    import os
    import time

    from core import paths

    folder = paths.tasks_dir() / "adhoc-zzzz"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "tools.json").write_text("[]", encoding="utf-8")
    old = time.time() - 30 * 86400
    os.utime(folder, (old, old))

    response = client.post("/api/maintenance/gc?maxAgeDays=7&dryRun=true")
    assert response.status_code == 200
    data = response.json()["data"]
    assert data["dryRun"] is True
    assert data["removed"] == 1
    assert folder.exists()

    # 刚创建的临时目录不该被当成垃圾
    fresh = paths.tasks_dir() / "adhoc-yyyy"
    fresh.mkdir(parents=True, exist_ok=True)

    real = client.post("/api/maintenance/gc?maxAgeDays=7").json()["data"]
    assert real["dryRun"] is False
    assert real["removed"] == 1  # 只删旧的
    assert not folder.exists()
    assert fresh.exists()


def test_runs_list_exposes_queue(client):
    body = client.get("/api/runs").json()["data"]
    assert "queue" in body and isinstance(body["queue"], list)
    assert "active" in body
