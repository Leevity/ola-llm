"""路由共享工具：统一 ``{ok, data}`` 响应与异常映射。"""

from __future__ import annotations

from typing import Any

from fastapi import HTTPException
from fastapi.responses import JSONResponse

from core.services import HealthBlocked, RunConflict
from core.spec import HealthReport


def ok(data: Any = None) -> dict:
    return {"ok": True, "data": data}


def fail(code: str, message: str, status: int = 400, detail: dict | None = None) -> JSONResponse:
    return JSONResponse(
        {"ok": False, "code": code, "message": message, "detail": detail or {}}, status_code=status
    )


def http_error(status: int, code: str, message: str, detail: dict | None = None) -> HTTPException:
    return HTTPException(
        status_code=status,
        detail={"ok": False, "code": code, "message": message, "detail": detail or {}},
    )


def handle_exception(exc: Exception) -> JSONResponse:
    if isinstance(exc, HealthBlocked):
        return fail(
            "HEALTH_BLOCKED",
            f"体检验证未通过（{exc.report.verdict}），未创建 run",
            422,
            {"health": exc.report.model_dump(mode="json")},
        )
    if isinstance(exc, RunConflict):
        return fail("RUN_CONFLICT", f"已有运行中的 run: {exc.run_id}", 409, {"runId": exc.run_id})
    if isinstance(exc, FileNotFoundError):
        return fail("NOT_FOUND", str(exc), 404)
    if isinstance(exc, PermissionError):
        return fail("CONFLICT", str(exc), 409)
    if isinstance(exc, FileExistsError):
        return fail("EXISTS", str(exc), 409)
    if isinstance(exc, (ValueError, KeyError)):
        return fail("BAD_REQUEST", str(exc), 400)
    return fail("INTERNAL", f"{type(exc).__name__}: {exc}", 500)


def health_blocked_response(report: HealthReport) -> JSONResponse:
    return fail("HEALTH_BLOCKED", "体检验证未通过，未创建 run", 422, {"health": report.model_dump(mode="json")})
