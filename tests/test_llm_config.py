"""LLM 合成端点的配置优先级、模型探测与失败诊断（纯 mock，不需要本地服务）。"""

from __future__ import annotations

import httpx
import pytest

from core import envcheck, llm
from core.spec import LLMConfig


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("MINIMIND_STUDIO_HOME", str(tmp_path / "home"))
    from core import paths

    paths.ensure_layout()
    return tmp_path / "home"


@pytest.fixture(autouse=True)
def _clear_cache():
    llm._CACHE.clear()
    llm._FAILURES.clear()
    yield
    llm._CACHE.clear()
    llm._FAILURES.clear()


class _Resp:
    def __init__(self, payload):
        self._payload = payload

    def raise_for_status(self):
        return None

    def json(self):
        return self._payload


def test_config_precedence_env_over_yaml_over_task(home, monkeypatch):
    task_cfg = LLMConfig(endpoint="http://task/v1", model="from-task")
    monkeypatch.setenv("MINIMIND_STUDIO_LLM_ENDPOINT", "http://env/v1")
    monkeypatch.setenv("MINIMIND_STUDIO_LLM_MODEL", "from-env")
    cfg = llm.resolve_config(task_cfg)
    assert cfg.endpoint == "http://env/v1"
    assert cfg.model == "from-env"
    assert cfg.max_concurrency == task_cfg.max_concurrency  # 其它字段不丢

    monkeypatch.delenv("MINIMIND_STUDIO_LLM_ENDPOINT")
    monkeypatch.delenv("MINIMIND_STUDIO_LLM_MODEL")
    assert llm.resolve_config(task_cfg).endpoint == "http://task/v1"


def test_yaml_overrides_task_defaults(home, monkeypatch):
    from core import paths
    from core.config import load
    from core.spec import dump_yaml

    cfg_path = paths.config_path()
    current = load().model_dump()
    dump_yaml({**current, "llm_endpoint": "http://yaml/v1", "llm_model": "from-yaml"}, cfg_path)
    cfg = llm.resolve_config()
    assert cfg.endpoint == "http://yaml/v1"
    assert cfg.model == "from-yaml"


def test_list_models_handles_both_shapes(home, monkeypatch):
    calls = []

    def fake_get(url, headers=None, timeout=None):
        calls.append(url)
        return _Resp({"data": [{"id": "local-a"}, {"id": "local-b"}]})

    monkeypatch.setattr(httpx, "get", fake_get)
    cfg = LLMConfig(endpoint="http://x/v1")
    assert llm.list_models(cfg) == ["local-a", "local-b"]
    llm.list_models(cfg)  # 缓存命中
    assert len(calls) == 1
    assert calls[0] == "http://x/models"


def test_preflight_auto_picks_first_model(home, monkeypatch):
    monkeypatch.setattr(httpx, "get", lambda *a, **k: _Resp({"models": ["a", "b"]}))
    resolved = llm.preflight(LLMConfig(model="auto"))
    assert resolved.model == "a"


def test_preflight_rejects_unknown_model_with_available_list(home, monkeypatch):
    monkeypatch.setattr(httpx, "get", lambda *a, **k: _Resp({"data": [{"id": "qwen-27b"}]}))
    with pytest.raises(RuntimeError) as exc:
        llm.preflight(LLMConfig(model="qwen3-8b"))
    assert "qwen-27b" in str(exc.value)
    assert "MINIMIND_STUDIO_LLM_MODEL" in str(exc.value)


def test_unreachable_endpoint_is_actionable_and_cached(home, monkeypatch):
    calls = []

    def boom(*a, **k):
        calls.append(1)
        raise OSError("connection refused")

    monkeypatch.setattr(httpx, "get", boom)
    cfg = LLMConfig()
    with pytest.raises(RuntimeError) as exc:
        llm.preflight(cfg)
    assert "LLM 端点不可用" in str(exc.value)
    with pytest.raises(RuntimeError) as second:
        llm.preflight(cfg)
    assert "不重试" in str(second.value)
    assert len(calls) == 1, "失败后 30s 内不应重复等待超时"


def test_envcheck_does_not_block_when_llm_is_offline(home, monkeypatch):
    monkeypatch.setattr(httpx, "get", lambda *a, **k: (_ for _ in ()).throw(OSError("offline")))
    report = envcheck.check()
    item = next(i for i in report["items"] if i["id"] == "llm_endpoint")
    assert item["level"] == "warn" and item["ok"] is False
    assert not any(i["level"] == "block" for i in report["items"] if i["id"] == "llm_endpoint")
