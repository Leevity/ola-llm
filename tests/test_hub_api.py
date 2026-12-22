"""Model Hub & Trainer REST API (``/api/v1/*``) 单元测试。

覆盖：
* Bearer Token 鉴权（401 拦截、回环默认行为、远程强制校验）
* 路径穿越防护（400/403）
* 健康与硬件探测（GPU/显存/磁盘/推理服务状态）
* 模型列表（base_hf / gguf）、异步拉取与轮询、安全删除
* ``llama-server`` 启停（强制 ``--skip-chat-parsing``、``127.0.0.1``、随机端口、API Key）
* 项目创建、体检、``hf_peft`` 训练提交、状态/进度/日志、三段评测、双量化 GGUF 导出与自动注册
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from fastapi.testclient import TestClient

from core import models as models_pkg, paths, runs as runs_pkg
from core.gpu import EnvInfo as GpuEnvInfo
from core.spec import BaseRef, DatasetRef, EngineRef, HyperParams, RunSpec, sha256_file
from tests.fixtures.fake_tokenizer import make_adapter

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "file_read",
            "parameters": {"type": "object", "properties": {"path": {"type": "string"}}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "web_search",
            "parameters": {"type": "object", "properties": {"query": {"type": "string"}}},
        },
    },
]

SYSTEM_TEXT = "你是本地工具路由器。"


def _make_row(user: str, name: str, args: dict) -> dict:
    return {
        "conversations": [
            {"role": "system", "content": SYSTEM_TEXT, "tools": json.dumps(TOOLS, ensure_ascii=False)},
            {"role": "user", "content": user},
            {
                "role": "assistant",
                "tool_calls": json.dumps(
                    [{"type": "function", "function": {"name": name, "arguments": args}}],
                    ensure_ascii=False,
                ),
            },
        ]
    }


def _sample_rows() -> list[dict]:
    rows = []
    for i in range(4):
        rows.append(_make_row(f"读取文件 README-{i}.md", "file_read", {"path": f"README-{i}.md"}))
        rows.append(_make_row(f"搜索关键词 Python-{i}", "web_search", {"query": f"Python-{i}"}))
    return rows


@pytest.fixture()
def hub_env(tmp_path: Path, monkeypatch):
    home = tmp_path / "home"
    repo = tmp_path / "minimind"
    (repo / "model").mkdir(parents=True)
    (repo / "model" / "model_minimind.py").write_text("", encoding="utf-8")

    monkeypatch.setenv("MINIMIND_STUDIO_HOME", str(home))
    monkeypatch.setenv("MINIMIND_STUDIO_REPO", str(repo))
    monkeypatch.delenv("OLA_LLM_API_TOKEN", raising=False)
    monkeypatch.delenv("MINIMIND_STUDIO_TOKEN", raising=False)

    paths.ensure_layout()
    (home / "config.yaml").write_text(
        f"host: 127.0.0.1\nport: 8730\nmax_workers: 1\nminimind_repo: {json.dumps(str(repo))}\n",
        encoding="utf-8",
    )

    fake_gpu = GpuEnvInfo(
        python="3.12.0",
        torch="2.4.0",
        transformers="4.46.0",
        cuda="12.4",
        gpu="RTX 4060 Ti",
        vram_total_mb=16384,
        vram_free_mb=15000,
        disk_free_gb=120.5,
        disk_total_gb=500.0,
        platform="test",
        device="cuda",
    )
    monkeypatch.setattr("server.routes.hub.detect_gpu", lambda: fake_gpu)

    from server.app import create_app

    app = create_app()
    with TestClient(app) as client:
        yield client, home, tmp_path


def _create_base_hf(home: Path, name: str = "qwen2.5-0.5b") -> models_pkg.ModelEntry:
    folder = paths.models_dir() / "hf" / name
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "config.json").write_text(
        json.dumps({"hidden_size": 896, "num_hidden_layers": 24, "vocab_size": 151936}),
        encoding="utf-8",
    )
    (folder / "model.safetensors").write_bytes(b"SAFETENSORS_FAKE_WEIGHTS")
    (folder / "tokenizer.json").write_text("{}", encoding="utf-8")
    return models_pkg.add_local(folder, name=name, linked=False, source="huggingface", repo=f"Qwen/{name}")


def _create_gguf(home: Path, filename: str = "demo-q4_k_m.gguf", source: str = "url") -> models_pkg.ModelEntry:
    folder = paths.models_dir() / "gguf"
    folder.mkdir(parents=True, exist_ok=True)
    fpath = folder / filename
    fpath.write_bytes(b"GGUF" + b"\x00" * 128)
    return models_pkg.add_local(fpath, name=fpath.stem, linked=False, source=source, repo=filename)


def _wait_pull_done(client: TestClient, job_id: str, headers: dict | None = None, timeout: float = 5.0) -> dict:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        resp = client.get(f"/api/v1/models/pull/{job_id}", headers=headers or {})
        assert resp.status_code == 200, resp.text
        data = resp.json()["data"]
        if data["status"] in {"done", "failed"}:
            return data
        time.sleep(0.05)
    raise AssertionError(f"pull job {job_id} did not finish within {timeout}s")


# --------------------------------------------------------------------------- #
# 1. 鉴权拦截测试
# --------------------------------------------------------------------------- #
def test_bearer_auth_enforced_when_token_configured(hub_env, monkeypatch):
    client, _home, _tmp = hub_env
    monkeypatch.setenv("OLA_LLM_API_TOKEN", "super-secret-token")

    assert client.get("/api/v1/health").status_code == 401
    assert client.get("/api/v1/models").status_code == 401
    assert client.get("/api/v1/health", headers={"Authorization": "Bearer wrong-token"}).status_code == 401
    assert client.get("/api/v1/health", headers={"X-Studio-Token": "super-secret-token"}).status_code == 401

    ok_resp = client.get("/api/v1/health", headers={"Authorization": "Bearer super-secret-token"})
    assert ok_resp.status_code == 200
    body = ok_resp.json()
    assert body["ok"] is True
    assert body["data"]["status"] == "ok"


def test_loopback_without_token_and_cross_site_guard(hub_env):
    client, _home, _tmp = hub_env
    assert client.get("/api/v1/health").status_code == 200
    cross = client.get("/api/v1/health", headers={"Origin": "https://evil.example"})
    assert cross.status_code == 403


def test_remote_host_requires_bearer_token(tmp_path: Path, monkeypatch):
    home = tmp_path / "remote_home"
    monkeypatch.setenv("MINIMIND_STUDIO_HOME", str(home))
    monkeypatch.setenv("OLA_LLM_API_TOKEN", "lan-token-123")
    paths.ensure_layout()
    from core.config import StudioConfig
    from server.app import create_app

    cfg = StudioConfig(host="0.0.0.0", port=8730, minimind_repo=str(tmp_path / "mm"))
    app = create_app(cfg)
    with TestClient(app) as client:
        assert client.get("/api/v1/models").status_code == 401
        assert client.get("/api/v1/models", headers={"Authorization": "Bearer lan-token-123"}).status_code == 200


# --------------------------------------------------------------------------- #
# 2. 健康探测
# --------------------------------------------------------------------------- #
def test_health_returns_gpu_vram_disk_and_serve_state(hub_env):
    client, _home, _tmp = hub_env
    resp = client.get("/api/v1/health")
    assert resp.status_code == 200
    data = resp.json()["data"]
    assert data["status"] == "ok"
    assert data["gpu"] == "RTX 4060 Ti"
    assert data["vram_total_mb"] == 16384
    assert data["vram_free_mb"] == 15000
    assert data["disk_free_gb"] is not None
    assert data["disk_free_bytes"] > 0
    assert data["serve"]["running"] is False


# --------------------------------------------------------------------------- #
# 3. 路径穿越防护
# --------------------------------------------------------------------------- #
def test_path_traversal_protections(hub_env):
    client, home, tmp = hub_env

    # raw / encoded traversal on model DELETE
    r1 = client.delete("/api/v1/models/..%2F..%2Fetc%2Fpasswd")
    assert r1.status_code in (400, 403), r1.text

    # traversal in model pull repo / filename
    r2 = client.post("/api/v1/models/pull", json={"source": "modelscope", "model": "../evil"})
    assert r2.status_code == 400
    r3 = client.post(
        "/api/v1/models/pull",
        json={"source": "huggingface", "model": "Qwen/Qwen2.5-0.5B-Instruct", "filename": "../../secret.gguf"},
    )
    assert r3.status_code == 400

    # traversal in project_id / run_id
    r4 = client.post(
        "/api/v1/projects",
        json={"project_id": "../escape", "system_txt": "s", "tools_json": TOOLS, "dataset_jsonl": _sample_rows()},
    )
    assert r4.status_code == 400
    r5 = client.get("/api/v1/runs/..%2Fsecret")
    assert r5.status_code in (400, 403)

    # tampered index.json pointing outside controlled models_dir must return 403 and keep file intact
    outside = tmp / "outside_important.gguf"
    outside.write_bytes(b"GGUF_DO_NOT_DELETE")
    entry = models_pkg.add_local(outside, name="evil", linked=False, source="local", repo="evil.gguf")
    r6 = client.delete(f"/api/v1/models/{entry.id}")
    assert r6.status_code == 403, r6.text
    assert outside.exists()


# --------------------------------------------------------------------------- #
# 4. 模型列表 / 异步拉取 / 删除
# --------------------------------------------------------------------------- #
def test_models_list_distinguishes_base_hf_and_gguf(hub_env):
    client, home, _tmp = hub_env
    _create_base_hf(home, "Qwen2.5-0.5B-Instruct")
    _create_gguf(home, "qwen2.5-0.5b-q4_k_m.gguf", source="url")

    resp = client.get("/api/v1/models")
    assert resp.status_code == 200
    items = resp.json()["data"]["models"]
    by_kind = {m["kind"]: m for m in items}
    assert "base_hf" in by_kind
    assert "gguf" in by_kind

    base = by_kind["base_hf"]
    assert base["id"] and base["path"] and base["size_bytes"] > 0 and base["sha256"] and base["source"] == "huggingface"

    gguf = by_kind["gguf"]
    assert gguf["quant"] == "Q4_K_M"
    assert gguf["size_bytes"] > 0
    assert gguf["sha256"]
    assert gguf["source"] == "url"

    only_gguf = client.get("/api/v1/models?kind=gguf&search=q4_k_m").json()["data"]["models"]
    assert len(only_gguf) == 1
    assert only_gguf[0]["kind"] == "gguf"
    only_base = client.get("/api/v1/models?kind=base_hf&search=instruct").json()["data"]["models"]
    assert len(only_base) == 1
    assert only_base[0]["kind"] == "base_hf"
    empty_search = client.get("/api/v1/models?search=does-not-exist").json()["data"]["models"]
    assert empty_search == []


def test_models_pull_repo_and_url_then_delete(hub_env, monkeypatch):
    client, _home, _tmp = hub_env

    def fake_download_repo(source, repo, *, revision="main", filename=None, target_dir, on_progress=None):
        target_dir.mkdir(parents=True, exist_ok=True)
        (target_dir / "config.json").write_text(json.dumps({"hidden_size": 896}), encoding="utf-8")
        (target_dir / "model.safetensors").write_bytes(b"FAKE_REPO_WEIGHTS")
        return target_dir

    def fake_download_url(url, target_file, *, on_progress=None):
        target_file.parent.mkdir(parents=True, exist_ok=True)
        target_file.write_bytes(b"GGUF" + b"X" * 64)
        if on_progress:
            on_progress({"downloaded_bytes": 68, "total_bytes": 68, "progress": 1.0, "speed_bps": 1000})
        return target_file

    monkeypatch.setattr("server.hub.download_from_repo", fake_download_repo)
    monkeypatch.setattr("server.hub.download_from_url", fake_download_url)

    # pull base_hf from modelscope
    r_repo = client.post(
        "/api/v1/models/pull",
        json={"source": "modelscope", "model": "Qwen/Qwen2.5-0.5B-Instruct"},
    )
    assert r_repo.status_code == 200, r_repo.text
    job_id = r_repo.json()["data"]["job_id"]
    done_repo = _wait_pull_done(client, job_id)
    assert done_repo["status"] == "done", done_repo
    assert done_repo["progress"] == 1.0
    assert done_repo["model_id"] == "modelscope/Qwen/Qwen2.5-0.5B-Instruct@main"

    # pull single GGUF from URL
    r_url = client.post(
        "/api/v1/models/pull",
        json={"source": "url", "model": "https://example.com/models/tiny-q8_0.gguf"},
    )
    assert r_url.status_code == 200, r_url.text
    url_job_id = r_url.json()["data"]["job_id"]
    done_url = _wait_pull_done(client, url_job_id)
    assert done_url["status"] == "done", done_url
    gguf_id = done_url["model_id"]
    gguf_path = Path(done_url["path"])
    assert gguf_path.exists()

    # delete GGUF safely
    del_resp = client.delete(f"/api/v1/models/{gguf_id}")
    assert del_resp.status_code == 200, del_resp.text
    assert del_resp.json()["data"]["deleted"] is True
    assert not gguf_path.exists()

    # missing job -> 404
    assert client.get("/api/v1/models/pull/pull-nonexistent").status_code == 404


# --------------------------------------------------------------------------- #
# 5. llama-server 启停
# --------------------------------------------------------------------------- #
def test_serve_start_and_stop(hub_env, monkeypatch, tmp_path: Path):
    client, home, _tmp = hub_env
    base = _create_base_hf(home)
    gguf = _create_gguf(home, "router-q4_k_m.gguf")

    fake_bin = tmp_path / "llama-server"
    fake_bin.write_text("#!/bin/sh\n", encoding="utf-8")
    monkeypatch.setenv("OLA_LLM_LLAMA_SERVER", str(fake_bin))

    captured: dict = {}

    class FakeProc:
        def __init__(self, argv, **kwargs):
            captured["argv"] = argv
            captured["kwargs"] = kwargs
            self.pid = 43210
            self._alive = True

        def poll(self):
            return None if self._alive else 0

        def wait(self, timeout=None):
            self._alive = False
            return 0

        def terminate(self):
            self._alive = False

        def kill(self):
            self._alive = False

    monkeypatch.setattr("server.hub.subprocess.Popen", FakeProc)
    wait_ready = MagicMock()
    monkeypatch.setattr("server.hub._wait_serve_ready", wait_ready)
    if hasattr(os, "killpg"):
        monkeypatch.setattr("server.hub.os.killpg", lambda pid, sig: None)
        monkeypatch.setattr("server.hub.os.getpgid", lambda pid: pid)

    # non-GGUF must be rejected
    bad = client.post("/api/v1/serve/start", json={"model_id": base.id})
    assert bad.status_code == 400
    assert bad.json()["code"] == "NOT_GGUF"

    # start GGUF
    start = client.post("/api/v1/serve/start", json={"model_id": gguf.id, "ctx_size": 2048})
    assert start.status_code == 200, start.text
    info = start.json()["data"]
    assert info["running"] is True
    assert info["host"] == "127.0.0.1"
    assert info["port"] > 0
    assert info["api_key"]
    assert info["endpoint"] == f"http://127.0.0.1:{info['port']}/v1"
    argv = captured["argv"]
    assert "--skip-chat-parsing" in argv
    assert "--host" in argv and argv[argv.index("--host") + 1] == "127.0.0.1"
    assert "--api-key" in argv
    wait_ready.assert_called_once()
    assert wait_ready.call_args.kwargs["port"] == info["port"]

    # invalid host flag injection rejected
    bad_host = client.post("/api/v1/serve/start", json={"model_id": gguf.id, "host": "--bad"})
    assert bad_host.status_code == 400
    assert bad_host.json()["code"] == "BAD_REQUEST"

    # deleting an in-use model is blocked (409)
    in_use = client.delete(f"/api/v1/models/{gguf.id}")
    assert in_use.status_code == 409
    assert in_use.json()["code"] == "MODEL_IN_USE"

    # health reflects running serve state
    health = client.get("/api/v1/health").json()["data"]
    assert health["serve"]["running"] is True
    assert health["serve"]["model_id"] == gguf.id

    # stop
    stop = client.post("/api/v1/serve/stop")
    assert stop.status_code == 200
    assert stop.json()["data"]["running"] is False
    assert stop.json()["data"]["stopped"] is True
    assert client.get("/api/v1/health").json()["data"]["serve"]["running"] is False


def test_wait_serve_ready_polls_health_until_200(monkeypatch):
    from server.hub import _wait_serve_ready

    class FakeProc:
        returncode = None

        def poll(self):
            return None

    calls: list[tuple[str, int, str]] = []
    outcomes = [False, False, True]

    def fake_probe(host: str, port: int, api_key: str) -> bool:
        calls.append((host, port, api_key))
        return outcomes.pop(0)

    monkeypatch.setattr("server.hub._probe_serve_health", fake_probe)
    _wait_serve_ready(
        FakeProc(), host="127.0.0.1", port=19001, api_key="k-123", timeout=1.0, poll_interval=0.001
    )
    assert calls == [("127.0.0.1", 19001, "k-123")] * 3

    monkeypatch.setattr("server.hub._probe_serve_health", lambda *a: False)
    with pytest.raises(TimeoutError):
        _wait_serve_ready(
            FakeProc(), host="127.0.0.1", port=19001, api_key="k-123", timeout=0.02, poll_interval=0.002
        )

    class DeadProc(FakeProc):
        returncode = 7

        def poll(self):
            return 7

    with pytest.raises(RuntimeError, match="exit=7"):
        _wait_serve_ready(
            DeadProc(), host="127.0.0.1", port=19001, api_key="k-123", timeout=0.5, poll_interval=0.002
        )


# --------------------------------------------------------------------------- #
# 6. 项目创建 -> 体检 -> 训练提交 -> 状态查询 -> 三段评测 -> 双量化导出与注册
# --------------------------------------------------------------------------- #
def test_project_check_train_eval_and_export_flow(hub_env, monkeypatch):
    client, home, _tmp = hub_env
    base = _create_base_hf(home, "Qwen2.5-0.5B-Instruct")
    rows = _sample_rows()
    dataset_jsonl = "\n".join(json.dumps(r, ensure_ascii=False) for r in rows)

    # 1) Create project
    created = client.post(
        "/api/v1/projects",
        json={
            "project_id": "ola-admin-demo",
            "name": "Ola Admin Brain",
            "base": base.id,
            "system_txt": SYSTEM_TEXT,
            "tools_json": TOOLS,
            "dataset_jsonl": dataset_jsonl,
        },
    )
    assert created.status_code == 200, created.text
    proj = created.json()["data"]
    assert proj["project_id"] == "ola-admin-demo"
    assert proj["dataset_rows"] == len(rows)
    proj_dir = Path(proj["dir"])
    assert (proj_dir / "system.txt").exists()
    assert (proj_dir / "tools.json").exists()
    assert (proj_dir / "dataset.jsonl").exists()

    # 2) Check dataset using real core.services.run_health with FakeTokenizer adapter
    monkeypatch.setattr("server.routes.hub._tokenizer", lambda task, req: make_adapter())
    checked = client.post("/api/v1/projects/ola-admin-demo/check", json={"max_seq_len": 2048})
    assert checked.status_code == 200, checked.text
    check_data = checked.json()["data"]
    assert check_data["verdict"] in {"pass", "warn", "block"}
    assert isinstance(check_data["block"], list)
    assert isinstance(check_data["warn"], list)
    assert check_data["dataset_rows"] == len(rows)

    # 3) Train (mock jobs.submit to verify hf_peft + auto VRAM hyperparams)
    submit_mock = MagicMock(
        return_value={"runId": "20261222-1700-abcd", "status": "queued", "queued": False, "reused": False}
    )
    monkeypatch.setattr(client.app.state.jobs, "submit", submit_mock)
    trained = client.post("/api/v1/projects/ola-admin-demo/train", json={"base": base.id})
    assert trained.status_code == 200, trained.text
    train_data = trained.json()["data"]
    assert train_data["engine"] == "hf_peft"
    assert train_data["run_id"] == "20261222-1700-abcd"
    assert train_data["hyperparams"]["batch_size"] == 4  # 16GB VRAM auto rule
    assert train_data["hyperparams"]["dtype"] == "bfloat16"
    assert submit_mock.call_args.kwargs["base"]["engine"] == "hf_peft"

    # Prepare a completed run on disk
    spec = RunSpec(
        run_id="20261222-1700-abcd",
        task_id="ola-admin-demo",
        status="done",
        base=BaseRef(
            name=base.name,
            path=str(base.resolved()),
            sha256=base.sha256,
            format="transformers",
            tokenizer_path=str(base.resolved()),
        ),
        engine=EngineRef(name="hf_peft"),
        dataset=DatasetRef(sha256="d" * 64, rows=len(rows)),
        hyperparams=HyperParams(batch_size=4, accumulation_steps=2, dtype="bfloat16"),
    )
    spec.save()
    (spec.dir() / "events.jsonl").write_text(
        json.dumps({"t": "step", "step": 12, "total_steps": 24, "epoch": 1, "loss": 0.4321, "lr": 1e-4, "eta_s": 30})
        + "\n",
        encoding="utf-8",
    )
    (spec.dir() / "console.log").write_text("line1\nline2\nstep=12/24 loss=0.4321\n", encoding="utf-8")

    # 4) GET run status with progress and log tail
    status_resp = client.get("/api/v1/runs/20261222-1700-abcd?tail=2")
    assert status_resp.status_code == 200, status_resp.text
    st = status_resp.json()["data"]
    assert st["status"] == "done"
    assert st["engine"] == "hf_peft"
    assert st["progress"]["step"] == 12
    assert st["progress"]["loss"] == 0.4321
    assert len(st["log_tail"]) == 2
    assert "loss=0.4321" in st["log_tail"][-1]

    # 5) Evaluate (3-segment raw predictions -> real core.eval.aggregate)
    raw_eval = [
        {
            "kind": "backtest",
            "text": "读取 README.md",
            "gt": {"name": "file_read", "arguments": {"path": "README.md"}},
            "pred": {"name": "file_read", "arguments": {"path": "README.md"}},
            "raw": '<tool_call>{"name":"file_read","arguments":{"path":"README.md"}}</tool_call>',
        },
        {
            "kind": "holdout",
            "text": "搜索 fastapi",
            "gt": {"name": "web_search", "arguments": {"query": "fastapi"}},
            "pred": {"name": "web_search", "arguments": {"query": "fastapi"}},
            "raw": '<tool_call>{"name":"web_search","arguments":{"query":"fastapi"}}</tool_call>',
        },
        {
            "kind": "generalization",
            "text": "帮我查一下 fast api 文档",
            "gt": {"name": "web_search", "arguments": {"query": "fastapi"}},
            "pred": {"name": "file_read", "arguments": {"path": "fastapi"}},
            "raw": '<tool_call>{"name":"file_read","arguments":{"path":"fastapi"}}</tool_call>',
        },
    ]
    (spec.dir() / "eval_raw.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in raw_eval) + "\n",
        encoding="utf-8",
    )
    eval_resp = client.post("/api/v1/runs/20261222-1700-abcd/evaluate", json={})
    assert eval_resp.status_code == 200, eval_resp.text
    ev = eval_resp.json()["data"]
    assert ev["metrics"]["evaluated_segments"] == ["backtest", "holdout", "generalization"]
    assert ev["gate_passed"] is False  # generalization missed
    assert ev["release_gate"]["passed"] is False
    assert len(ev["top_mistakes"]) == 1
    assert ev["top_mistakes"][0]["segment"] == "generalization"

    # 6) Export Q8_0,Q4_K_M and auto-register into gguf model library
    def fake_run_export(run_spec, config, formats, *, quant_types=None, on_event=None, on_log=None):
        assert quant_types == ["Q8_0", "Q4_K_M"]
        gguf_out = run_spec.dir() / "exports" / "gguf"
        gguf_out.mkdir(parents=True, exist_ok=True)
        (gguf_out / "model-q8_0.gguf").write_bytes(b"GGUF_Q8_DATA" * 8)
        (gguf_out / "model-q4_k_m.gguf").write_bytes(b"GGUF_Q4_DATA" * 4)
        return {"returncode": 0, "error": None, "status": {"gguf": {"state": "done"}}}

    monkeypatch.setattr("server.routes.hub.export_pkg.run_export", fake_run_export)
    export_resp = client.post(
        "/api/v1/runs/20261222-1700-abcd/export",
        json={"quant_types": "Q8_0,Q4_K_M"},
    )
    assert export_resp.status_code == 200, export_resp.text
    ex = export_resp.json()["data"]
    assert len(ex["files"]) == 2
    assert len(ex["registered_models"]) == 2
    quants = {f["quant"] for f in ex["files"]}
    assert quants == {"Q8_0", "Q4_K_M"}
    for f in ex["files"]:
        assert f["sha256"] == sha256_file(Path(f["path"]))
        assert f["size_bytes"] == Path(f["path"]).stat().st_size
        assert f["model_id"]

    # Confirm auto-registered in /api/v1/models as kind="gguf"
    all_models = client.get("/api/v1/models").json()["data"]["models"]
    gguf_models = [m for m in all_models if m["kind"] == "gguf" and m["source"] == "export"]
    assert {m["quant"] for m in gguf_models} == {"Q8_0", "Q4_K_M"}
