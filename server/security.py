"""远程访问保护。

默认只监听回环地址；一旦 ``host`` 改成 ``0.0.0.0`` 之类，所有 ``/api`` 请求必须带
``Authorization: Bearer <token>``。token 只从配置/环境变量读取，不落日志、不回显。
"""

from __future__ import annotations

import logging
from typing import Callable

from fastapi import Request
from fastapi.responses import JSONResponse

from core.config import StudioConfig

logger = logging.getLogger("minimind-studio.security")


def is_loopback(request: Request) -> bool:
    client = request.client.host if request.client else ""
    return client in {"127.0.0.1", "::1", "localhost", "testclient"}


def _token(request: Request) -> str | None:
    header = request.headers.get("authorization") or ""
    if header.lower().startswith("bearer "):
        return header[7:].strip()
    return request.headers.get("x-studio-token")


def build_guard(config: StudioConfig) -> Callable | None:
    if not config.is_remote:
        return None
    expected = config.effective_token()

    async def guard(request: Request, call_next):
        if request.url.path.startswith("/api"):
            provided = _token(request)
            if not provided or provided != expected:
                client = request.client.host if request.client else "?"
                logger.warning("拒绝未授权请求：%s %s from %s", request.method, request.url.path, client)
                return JSONResponse(
                    {"ok": False, "code": "UNAUTHORIZED", "message": "缺少或错误的 Bearer token"},
                    status_code=401,
                )
        return await call_next(request)

    return guard
