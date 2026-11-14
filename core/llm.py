"""LLM 合成端点的配置解析与预检。

历史实现把 ``qwen3-8b`` 和 ``http://127.0.0.1:1234/v1`` 写死在 ``LLMConfig``
默认值里，而本机只有 27B / 2B / MiniMax 的 GGUF —— 端点一换就报含糊的
「404 model not found」。这里做三件事：

1. 配置优先级：环境变量 > ``config.yaml`` 的 ``llm_*`` > 任务里的 ``generation.llm``；
2. ``model: auto`` 时从 ``GET /v1/models`` 自动选一个可用模型；
3. 合成前预检端点与模型名，失败时给出可执行的修复指引，而不是等 51 个意图
   并发重试完才抛一堆一样的错。

模块级缓存按 ``(endpoint, token)`` 记忆可用模型，避免每个意图都探测一次。
"""

from __future__ import annotations

import os
import time
from typing import Any

from .config import load as load_config
from .spec import LLMConfig

ENV_ENDPOINT = "MINIMIND_STUDIO_LLM_ENDPOINT"
ENV_MODEL = "MINIMIND_STUDIO_LLM_MODEL"
ENV_TIMEOUT = "MINIMIND_STUDIO_LLM_TIMEOUT"

_CACHE: dict[tuple[str, str], list[str]] = {}
_FAILURES: dict[tuple[str, str], float] = {}
FAIL_TTL_S = 30.0


def resolve_config(task_llm: LLMConfig | None = None) -> LLMConfig:
    """合并三层配置；任务里的其它字段（并发、重试、每批条数）保持不变。"""
    base = task_llm or LLMConfig()
    values: dict[str, Any] = {}
    config = load_config()
    for attr, cfg_attr in (
        ("endpoint", "llm_endpoint"),
        ("model", "llm_model"),
        ("timeout_s", "llm_timeout_s"),
    ):
        value = getattr(config, cfg_attr, None)
        if value:
            values[attr] = value
    if os.environ.get(ENV_ENDPOINT):
        values["endpoint"] = os.environ[ENV_ENDPOINT]
    if os.environ.get(ENV_MODEL):
        values["model"] = os.environ[ENV_MODEL]
    if os.environ.get(ENV_TIMEOUT):
        values["timeout_s"] = float(os.environ[ENV_TIMEOUT])
    return base.model_copy(update=values) if values else base


def api_key(cfg: LLMConfig) -> str | None:
    return os.environ.get(cfg.api_key_env) if cfg.api_key_env else None


def _models_url(endpoint: str) -> str:
    root = endpoint.rstrip("/")
    return root[:-3] + "/models" if root.endswith("/v1") else root + "/models"


def list_models(cfg: LLMConfig, *, force: bool = False) -> list[str]:
    """GET /v1/models；兼容常见的 ``{"data":[{"id":...}]}`` 与 ``{"models":[...]}``。"""
    key = (cfg.endpoint, api_key(cfg) or "")
    if not force and key in _CACHE:
        return _CACHE[key]
    # 端点挂掉时不要每次（环境页轮询 / 51 个意图并发）都等满超时
    last_failure = _FAILURES.get(key)
    if not force and last_failure and time.time() - last_failure < FAIL_TTL_S:
        raise RuntimeError(
            f"LLM 端点 {cfg.endpoint} 刚探测失败，{int(FAIL_TTL_S)}s 内不重试；"
            f"修好服务后再合成，或用 {ENV_ENDPOINT} 换一个端点。"
        )
    import httpx

    headers = {"Authorization": f"Bearer {api_key(cfg)}"} if api_key(cfg) else {}
    try:
        resp = httpx.get(_models_url(cfg.endpoint), headers=headers, timeout=min(cfg.timeout_s, 10.0))
        resp.raise_for_status()
        data = resp.json()
    except Exception as exc:  # noqa: BLE001 - 统一转成可执行的诊断
        _FAILURES[key] = time.time()
        raise RuntimeError(
            f"LLM 端点不可用：{cfg.endpoint}（{type(exc).__name__}: {exc}）。"
            f"请启动一个 OpenAI 兼容服务（LM Studio / llama.cpp server / Ollama），"
            f"或用 {ENV_ENDPOINT} / config.yaml 的 llm_endpoint 指向已有服务。"
        ) from exc
    _FAILURES.pop(key, None)

    raw = data.get("data") if isinstance(data, dict) else data
    if not isinstance(raw, list):
        raw = data.get("models", []) if isinstance(data, dict) else []
    names: list[str] = []
    for item in raw:
        if isinstance(item, str):
            names.append(item)
        elif isinstance(item, dict) and item.get("id"):
            names.append(str(item["id"]))
    _CACHE[key] = names
    return names


def preflight(cfg: LLMConfig | None = None, *, force: bool = False) -> LLMConfig:
    """探测端点并确定最终模型名；失败时抛带指引的 RuntimeError。"""
    cfg = resolve_config(cfg)
    models = list_models(cfg, force=force)
    if not models:
        raise RuntimeError(
            f"LLM 端点 {cfg.endpoint} 没有返回任何可用模型；"
            f"请先在服务里加载一个模型（本地 GGUF 见 D:/llm/models 或改成 {ENV_MODEL}=<模型名>）。"
        )
    if cfg.model == "auto":
        chosen = models[0]
        return cfg.model_copy(update={"model": chosen})
    if cfg.model not in models:
        raise RuntimeError(
            f"模型 {cfg.model!r} 不在 {cfg.endpoint} 的可用列表里。"
            f"可选：{', '.join(models[:8])}{' …' if len(models) > 8 else ''}。"
            f"用 {ENV_MODEL} / config.yaml 的 llm_model 指定，或设为 auto 自动选择。"
        )
    return cfg
