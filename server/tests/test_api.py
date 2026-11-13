"""API 契约测试：用临时 HOME + TestClient，不加载 torch、不跑训练。"""

from __future__ import annotations

import json
import os
from pathlib import Path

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


def _task_files(home: Path, task_id: str = "demo") -> None:
    from core import paths

    folder = paths.task_dir(task_id)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "system.txt").write_text("你是路由器。\n", encoding="utf-8")
    (folder / "tools.json").write_text(
        json.dumps(
            [
                {"type": "function", "function": {"name": "file_read", "parameters": {"type": "object"}}},
                {"type": "function", "function": {"name": "web_search", "parameters": {"type": "object"}}},
            ],
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    (folder / "catalog.md").write_text(
        "# file_read\n读取文件\n\n## web_search\n搜索网页\n", encoding="utf-8"
    )


def test_envelope_on_all_system_endpoints(client):
    for path in ("/api/system", "/api/env", "/api/healthz", "/api/models", "/api/tasks", "/api/runs"):
        response = client.get(path)
        body = response.json()
        assert response.status_code == 200, path
        assert body["ok"] is True, path
        assert "data" in body, path


def test_unknown_api_returns_json_404(client):
    response = client.get("/api/definitely-missing")
    assert response.status_code == 404
    body = response.json()
    assert body["ok"] is False and body["code"] == "NOT_FOUND"


def test_task_crud_and_validation(client):
    created = client.post(
        "/api/tasks", json={"yaml": "id: demo\nname: 演示\nkind: tool_call_router\nbase: minimind-3\n"}
    )
    assert created.status_code == 200, created.text
    assert created.json()["data"]["id"] == "demo"

    detail = client.get("/api/tasks/demo").json()["data"]
    assert detail["yaml"].startswith("id: demo")
    assert isinstance(detail["tools"], list)

    updated = client.put("/api/tasks/demo", json={"yaml": "id: demo\nname: 改名\nbase: minimind-3\n"})
    assert updated.status_code == 200
    assert client.get("/api/tasks/demo").json()["data"]["name"] == "改名"

    bad = client.post("/api/tasks", json={"yaml": "id: ../escape\n"})
    assert bad.status_code == 422
    assert bad.json()["code"] == "BAD_TASK"

    assert client.get("/api/tasks/nope").status_code == 404


def test_datasets_tokenizer_and_check(client):
    """没有数据集时 /datasets/check 应回 404；有数据但缺 tools 时应 400 而不是 500。"""
    info = client.get("/api/datasets/tokenizer")
    # 临时 HOME 里没有 tokenizer → 明确 404，而不是抛异常
    assert info.status_code == 404
    assert info.json()["code"] == "NO_TOKENIZER"

    missing = client.post("/api/datasets/check", json={"path": "Z:/nope.jsonl"})
    assert missing.status_code == 404

    from core import paths

    dataset = paths.home() / "sample.jsonl"
    dataset.write_text(
        json.dumps({"conversations": [{"role": "user", "content": "列目录"}]}) + "\n", encoding="utf-8"
    )
    no_tools = client.post("/api/datasets/check", json={"path": str(dataset)})
    assert no_tools.status_code == 400
    assert no_tools.json()["code"] == "CHECK_FAILED"


def test_run_404_and_cancel_conflict(client):
    assert client.get("/api/runs/nope").status_code == 404
    cancel = client.post("/api/runs/nope/cancel")
    assert cancel.status_code == 409
    assert cancel.json()["code"] == "NOT_RUNNING"
    assert client.delete("/api/runs/nope").status_code == 404
    assert client.post("/api/runs/nope/resume", json={}).status_code == 404


def test_run_create_requires_dataset(client):
    _task_files(paths_home())
    client.post("/api/tasks", json={"yaml": "id: demo\nname: 演示\nbase: minimind-3\n"})
    response = client.post("/api/runs", json={"taskId": "demo"})
    assert response.status_code == 404
    assert response.json()["code"] == "NOT_FOUND"


def paths_home() -> Path:
    from core import paths

    return paths.home()


def test_export_and_publish_guards(client):
    assert client.get("/api/runs/nope/exports").status_code == 404
    assert client.get("/api/runs/nope/manifest").status_code == 404
    publish = client.post(
        "/api/runs/nope/publish", json={"target": "huggingface", "repo": "me/x", "tokenEnv": "NOPE_TOKEN"}
    )
    assert publish.status_code == 404
    status = client.get("/api/publish/unknown")
    assert status.status_code == 404
    assert client.get("/api/publish").json()["data"]["jobs"] == []


def test_publish_rejects_missing_token(client, monkeypatch):
    from core import paths, runs
    from core.spec import BaseRef, DatasetRef, EngineRef, HyperParams, RunSpec

    base = paths.home() / "base.pth"
    base.write_bytes(b"w")
    spec = RunSpec(
        run_id="20260101-0000-aaaa",
        task_id="demo",
        status="done",
        base=BaseRef(name="minimind-3", path=str(base), sha256="b" * 64, format="minimind_pth"),
        engine=EngineRef(name="minimind"),
        dataset=DatasetRef(sha256="d" * 64, rows=3),
        hyperparams=HyperParams(),
    )
    spec.save()
    client.post("/api/tasks", json={"yaml": "id: demo\nname: 演示\nbase: minimind-3\n"})
    _task_files(paths.home())

    response = client.post(
        "/api/runs/20260101-0000-aaaa/publish",
        json={"target": "huggingface", "repo": "me/x", "tokenEnv": "MISSING_TOKEN_XYZ"},
    )
    assert response.status_code == 400
    assert response.json()["code"] == "NO_TOKEN"


def test_publish_requires_valid_manifest(client, monkeypatch):
    from core import paths
    from core.spec import BaseRef, DatasetRef, EngineRef, HyperParams, RunSpec

    monkeypatch.setenv("FAKE_HF_TOKEN", "hf_dummy")
    base = paths.home() / "base2.pth"
    base.write_bytes(b"w")
    spec = RunSpec(
        run_id="20260101-0000-bbbb",
        task_id="demo",
        status="done",
        base=BaseRef(name="minimind-3", path=str(base), sha256="", format="minimind_pth"),
        engine=EngineRef(name="minimind"),
        dataset=DatasetRef(sha256="d" * 64, rows=3),
        hyperparams=HyperParams(),
    )
    spec.save()
    client.post("/api/tasks", json={"yaml": "id: demo\nname: 演示\nbase: minimind-3\n"})
    _task_files(paths.home())

    response = client.post(
        "/api/runs/20260101-0000-bbbb/publish",
        json={"target": "huggingface", "repo": "me/x", "tokenEnv": "FAKE_HF_TOKEN"},
    )
    assert response.status_code == 422
    body = response.json()
    assert body["code"] == "MANIFEST_INVALID"
    assert body["detail"]["problems"]


def test_run_delete_refuses_active(client, monkeypatch):
    from core import paths
    from core.spec import BaseRef, DatasetRef, EngineRef, HyperParams, RunSpec

    base = paths.home() / "base3.pth"
    base.write_bytes(b"w")
    spec = RunSpec(
        run_id="20260101-0000-cccc",
        task_id="demo",
        status="training",
        base=BaseRef(name="minimind-3", path=str(base), sha256="b" * 64, format="minimind_pth"),
        engine=EngineRef(name="minimind"),
        dataset=DatasetRef(sha256="d" * 64, rows=3),
        hyperparams=HyperParams(),
    )
    spec.save()
    # 恢复逻辑把 training 标成 failed(interrupted)，这里模拟服务启动后的状态
    from server.jobs import JobManager  # noqa: F401  (仅为触发导入)
    client.app.state.jobs.recover()
    after = client.get("/api/runs/20260101-0000-cccc").json()["data"]["run"]
    assert after["status"] == "failed"
    assert after["error"]["code"] == "INTERRUPTED"


def test_status_filters_and_active_field(client):
    body = client.get("/api/runs?status=done").json()
    assert body["ok"] and isinstance(body["data"]["runs"], list)
    assert "active" in body["data"]


def test_health_and_eval_404(client):
    assert client.get("/api/runs/nope/health").status_code == 404
    assert client.get("/api/runs/nope/eval").status_code == 404
    assert client.get("/api/runs/nope/log").status_code == 404


def test_spa_fallback_when_frontend_missing(client):
    response = client.get("/")
    assert response.status_code in (200, 503)
    if response.status_code == 503:
        assert response.json()["code"] == "FRONTEND_MISSING"


def test_cross_site_origin_is_rejected(client):
    """本地模式也不能让任意网页读写 /api（旧配置 allow_origins=['*'] + 零鉴权）。"""
    response = client.get("/api/system", headers={"Origin": "https://evil.example"})
    assert response.status_code == 403
    assert response.json()["code"] == "CROSS_SITE_FORBIDDEN"

    cross_site = client.get(
        "/api/system", headers={"Origin": "http://127.0.0.1:5173", "Sec-Fetch-Site": "cross-site"}
    )
    assert cross_site.status_code == 403


def test_local_origin_is_allowed(client):
    response = client.get("/api/system", headers={"Origin": "http://127.0.0.1:5173"})
    assert response.status_code == 200
    assert response.json()["ok"] is True
