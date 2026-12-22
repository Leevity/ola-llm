"""Studio 服务：FastAPI + 单端口同源托管 ``web/dist``。

约定：

* 只在 ``core`` 之上做校验 / 调度 / 转发，业务逻辑留在 core；
* 所有响应都是 ``{ok, data}`` 或 ``{ok: false, code, message, detail}``；
* 默认仅监听回环地址；改 ``host`` 后强制 Bearer 鉴权。
"""

from __future__ import annotations

import os
import sys
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.exceptions import HTTPException as StarletteHTTPException

from core import __version__, paths
from core.config import StudioConfig, load as load_config

from .db import Index
from .events import EventBus
from .hub import PullJobManager, ServeManager
from .jobs import JobManager
from .routes import datasets, env, exports, hub, models, runs, system, tasks
from .security import allowed_origins, build_guard

API_PREFIX = "/api"
API_V1_PREFIX = "/api/v1"


def create_app(config: StudioConfig | None = None) -> FastAPI:
    config = config or load_config()
    paths.ensure_layout()
    index = Index()
    index.rebuild()
    bus = EventBus()
    jobs = JobManager(config=config, index=index, bus=bus)
    pull_jobs = PullJobManager()
    serve = ServeManager(config=config)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        # 顺序不可颠倒：recover() 末尾会调用 _pump() 拉起恢复的队列，
        # 而 _start() 需要事件循环引用；此前先 recover 会让队列永久僵死。
        jobs.start()
        jobs.recover()
        try:
            from core.maintenance import gc_adhoc

            result = gc_adhoc()
            if result["removed"]:
                print(f"[gc] 清理临时任务 {result['removed']} 个，释放 {result['bytes'] / 1e6:.1f} MB")
        except Exception as exc:  # noqa: BLE001 - 清理失败不该影响启动
            print(f"[gc] 跳过：{type(exc).__name__}: {exc}")
        yield
        serve.stop()
        await jobs.shutdown()

    app = FastAPI(title="MiniMind Studio", version=__version__, lifespan=lifespan)
    app.state.config = config
    app.state.index = index
    app.state.bus = bus
    app.state.jobs = jobs
    app.state.pull_jobs = pull_jobs
    app.state.serve = serve

    # 本地模式也不能放开 ``*``：任意网页都能读写本机 /api（含 publish 外传）。
    # 跨站请求的硬拦截在 build_guard，CORS 这里只放开回环同源与前端开发端口。
    app.middleware("http")(build_guard(config))
    app.add_middleware(
        CORSMiddleware,
        allow_origins=allowed_origins(config),
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.exception_handler(StudioError)
    async def _studio_error(_request: Request, exc: "StudioError"):
        return JSONResponse(
            status_code=exc.status,
            content={"ok": False, "code": exc.code, "message": exc.message, "detail": exc.detail},
        )

    @app.exception_handler(StarletteHTTPException)
    async def _http_error(request: Request, exc: StarletteHTTPException):
        # 统一信封不能依赖 web/dist 是否存在：未构建前端时 /api/* 的 404 也要遵守契约
        path = request.url.path
        if exc.status_code == 404 and (path == API_PREFIX or path.startswith(API_PREFIX + "/")):
            return JSONResponse(
                {"ok": False, "code": "NOT_FOUND", "message": "接口不存在"},
                status_code=404,
            )
        return JSONResponse({"detail": exc.detail}, status_code=exc.status_code, headers=exc.headers)

    for router in (system, env, models, tasks, datasets, runs, exports):
        app.include_router(router.router, prefix=API_PREFIX)
    app.include_router(hub.router, prefix=API_V1_PREFIX)

    # 同源静态前端（打包后的 web/dist）；开发时不存在也不影响 API
    _mount_frontend(app)
    return app


def _mount_frontend(app: FastAPI) -> None:
    dist = paths.WEB_DIST
    if not dist.exists():
        @app.get("/")
        async def _missing_frontend():
            return JSONResponse(
                {
                    "ok": False,
                    "code": "FRONTEND_MISSING",
                    "message": "web/dist 尚未构建：cd web && npm install && npm run build",
                },
                status_code=503,
            )

        return

    assets = dist / "assets"
    if assets.exists():
        app.mount("/assets", StaticFiles(directory=str(assets)), name="assets")

    @app.get("/{full_path:path}")
    async def _spa(full_path: str):
        if full_path.startswith(API_PREFIX.lstrip("/")):
            return JSONResponse({"ok": False, "code": "NOT_FOUND", "message": "接口不存在"}, status_code=404)
        candidate = dist / full_path
        if full_path and candidate.is_file():
            return FileResponse(candidate)
        return FileResponse(dist / "index.html")


class StudioError(Exception):
    def __init__(self, status: int, code: str, message: str, detail: dict | None = None):
        super().__init__(message)
        self.status = status
        self.code = code
        self.message = message
        self.detail = detail or {}


def main(argv: list[str] | None = None) -> int:
    import argparse

    import uvicorn

    parser = argparse.ArgumentParser(prog="studio")
    parser.add_argument("--host")
    parser.add_argument("--port", type=int)
    parser.add_argument("--open-browser", action="store_true")
    parser.add_argument("--reload", action="store_true")
    parser.add_argument("--check", action="store_true", help="只做依赖检测后退出")
    args = parser.parse_args(argv)

    config = load_config()
    if args.host:
        config.host = args.host
    if args.port:
        config.port = args.port

    if args.check:
        from core.envcheck import check as env_check

        result = env_check(config)
        for group in result["groups"]:
            print(f"[{group['label']}] {'OK' if group['ok'] else 'MISSING'}")
            for item in group["items"]:
                mark = "ok " if item["ok"] else item["level"][:4].upper()
                print(f"  {mark:5s} {item['message']}")
                if item.get("command"):
                    print(f"        → {item['command']}")
        return 0 if result["can_train"] else 1

    if config.is_remote and not config.effective_token():
        print("拒绝启动：host 不是回环地址时必须配置 token（config.yaml、OLA_LLM_API_TOKEN 或 MINIMIND_STUDIO_TOKEN）")
        return 2

    url = f"http://{config.host}:{config.port}"
    print(f"MiniMind Studio → {url}")
    if args.open_browser:
        import threading
        import webbrowser

        threading.Timer(1.2, lambda: webbrowser.open(url)).start()

    # uvicorn 的 factory 会重新 load 配置，这里把 --host/--port 落到环境变量，保证 /api/system 与实监听一致
    os.environ["MINIMIND_STUDIO_HOST"] = config.host
    os.environ["MINIMIND_STUDIO_PORT"] = str(config.port)

    uvicorn.run(
        "server.app:create_app",
        factory=True,
        host=config.host,
        port=config.port,
        reload=args.reload,
        log_level="info",
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
