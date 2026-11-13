"""服务端配置：直接复用 ``core.config``，这里只做请求期缓存。"""

from __future__ import annotations

from core.config import StudioConfig, load, save

__all__ = ["StudioConfig", "get", "reload", "update"]

_CACHE: StudioConfig | None = None


def get() -> StudioConfig:
    global _CACHE
    if _CACHE is None:
        _CACHE = load()
    return _CACHE


def reload() -> StudioConfig:
    global _CACHE
    _CACHE = load()
    return _CACHE


def update(**fields) -> StudioConfig:
    config = get()
    for key, value in fields.items():
        if hasattr(config, key) and value is not None:
            setattr(config, key, value)
    save(config)
    return config
