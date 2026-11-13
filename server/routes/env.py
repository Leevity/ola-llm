"""``GET /api/env``：依赖检测与安装引导命令。"""

from __future__ import annotations

from fastapi import APIRouter, Request

from core.envcheck import check

from ._helpers import ok

router = APIRouter(tags=["env"])


@router.get("/env")
def env(request: Request):
    return ok(check(request.app.state.config))


@router.post("/env/recheck")
def recheck(request: Request):
    from core.gpu import clear_cache

    clear_cache()
    return ok(check(request.app.state.config, force=True))
