"""``GET /api/system``：版本、GPU、显存、磁盘；``POST /api/maintenance/gc`` 手动清理。"""

from __future__ import annotations

from fastapi import APIRouter, Request

from core import paths, __version__
from core.gpu import detect

from ._helpers import fail, ok

router = APIRouter(tags=["system"])


@router.get("/system")
def system(request: Request):
    config = request.app.state.config
    env = detect()
    active = request.app.state.jobs.active()
    return ok(
        {
            "version": __version__,
            "home": str(paths.home()),
            "host": config.host,
            "port": config.port,
            "remote": config.is_remote,
            "env": env.to_dict(),
            "activeRun": active,
            "queue": request.app.state.jobs.queue(),
            "engine": {
                "minimindRepo": str(config.repo_path()),
                "minimindRepoExists": (config.repo_path() / "model" / "model_minimind.py").exists(),
                "llamaCpp": str(config.llama_cpp_convert_script()) if config.llama_cpp_convert_script() else None,
            },
            "frontendBuilt": paths.WEB_DIST.exists(),
        }
    )


@router.post("/maintenance/gc")
def maintenance_gc(maxAgeDays: float = 7, dryRun: bool = False):
    """清理过期的 ``tasks/adhoc-*`` 临时目录（无 task.yaml、无 run 引用）。"""
    from core.maintenance import gc_adhoc

    try:
        return ok(gc_adhoc(max_age_days=maxAgeDays, dry_run=dryRun))
    except Exception as exc:  # noqa: BLE001
        return fail("GC_FAILED", f"{type(exc).__name__}: {exc}", 500)


@router.get("/healthz")
def healthz():
    return ok({"status": "ok"})
