"""访问保护：本地回环防跨站、远程强制 Bearer。

默认只监听回环地址。即使如此，``allow_origins=["*"]`` + 零鉴权也会让**任意网页**
读取/写入本机全部 ``/api``（包括诱导 publish 外传），因此本地模式同样要过 guard：

* 带 ``Origin`` / ``Sec-Fetch-Site: cross-site`` 且来源不是回环地址 → 403；
* CORS 只放行回环地址上的同源与 Vite 开发端口，不再用 ``*``。

一旦 ``host`` 改成 ``0.0.0.0`` 之类，所有 ``/api`` 请求必须带
``Authorization: Bearer <token>``，并用常量时间比较。token 只从配置/环境变量读取，
不落日志、不回显。
"""

from __future__ import annotations

import hmac
import logging
from typing import Callable
from urllib.parse import urlparse

from fastapi import Request
from fastapi.responses import JSONResponse

from core.config import StudioConfig

logger = logging.getLogger("minimind-studio.security")

LOOPBACK_HOSTS = {"127.0.0.1", "localhost", "::1", "[::1]", "testserver"}
DEV_PORTS = (5173, 5174, 4173)


def is_loopback(request: Request) -> bool:
    client = request.client.host if request.client else ""
    return client in {"127.0.0.1", "::1", "localhost", "testclient"}


def allowed_origins(config: StudioConfig) -> list[str]:
    """CORS 白名单：本地同源 + 常见前端开发端口；远程模式不放行任何跨源。"""
    if config.is_remote:
        return []
    ports = sorted({int(config.port), *DEV_PORTS})
    return [f"http://{host}:{port}" for host in ("127.0.0.1", "localhost") for port in ports]


def _origin_is_local(origin: str) -> bool:
    try:
        parsed = urlparse(origin)
    except ValueError:
        return False
    host = (parsed.hostname or "").lower()
    return host in LOOPBACK_HOSTS and parsed.scheme in {"http", "https"}


def _token(request: Request) -> str | None:
    header = request.headers.get("authorization") or ""
    if header.lower().startswith("bearer "):
        return header[7:].strip()
    return request.headers.get("x-studio-token")


def build_guard(config: StudioConfig) -> Callable:
    """始终返回 guard（本地模式也要防跨站）。"""
    expected = config.effective_token()

    async def guard(request: Request, call_next):
        path = request.url.path
        if not path.startswith("/api"):
            return await call_next(request)

        if config.is_remote:
            provided = _token(request)
            if not expected or not provided or not hmac.compare_digest(provided, expected):
                client = request.client.host if request.client else "?"
                logger.warning("拒绝未授权请求：%s %s from %s", request.method, path, client)
                return JSONResponse(
                    {"ok": False, "code": "UNAUTHORIZED", "message": "缺少或错误的 Bearer token"},
                    status_code=401,
                )
            return await call_next(request)

        origin = request.headers.get("origin")
        fetch_site = (request.headers.get("sec-fetch-site") or "").lower()
        if (origin and not _origin_is_local(origin)) or fetch_site == "cross-site":
            logger.warning("拒绝跨站请求：%s %s (origin=%s)", request.method, path, origin or "-")
            return JSONResponse(
                {"ok": False, "code": "CROSS_SITE_FORBIDDEN", "message": "本地模式不接受跨站请求"},
                status_code=403,
            )
        return await call_next(request)

    return guard
