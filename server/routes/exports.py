"""导出与发布：四种格式导出、manifest/zip 打包、HF / ModelScope 直传。

作业记录落盘在 ``HOME/exports/jobs.json``（见 :mod:`core.publish.jobs`），服务重启不丢；
导出与发布都可取消：导出杀子进程树，发布在每个文件之间检查取消标记。
"""

from __future__ import annotations

import threading
import time
import traceback

from fastapi import APIRouter, Request
from pydantic import BaseModel, Field

from core import publish as publish_pkg, runs as runs_pkg, tasks as tasks_pkg
from core.engines.convert import export as export_pkg
from core.publish import jobs as jobs_pkg
from core.services import ProcessRunner

from ._helpers import fail, ok

router = APIRouter(tags=["exports"])

# 正在跑的导出子进程，取消时用得上；键是 jobId
_RUNNERS: dict[str, ProcessRunner] = {}
_RUNNERS_LOCK = threading.Lock()


class ExportPayload(BaseModel):
    formats: list[str] = Field(default_factory=lambda: ["lora", "merged"])


class PublishPayload(BaseModel):
    target: str = Field(pattern="^(huggingface|modelscope)$")
    repo: str
    tokenEnv: str = "HF_TOKEN"
    private: bool = True
    version: str | None = None
    # 显式跳过发布门禁（仅用于实验性产物）；仍会写进 manifest 以便追溯
    force: bool = False


# --------------------------------------------------------------------------- #
@router.get("/runs/{run_id}/exports")
def list_exports(run_id: str, request: Request):
    try:
        spec = runs_pkg.load(run_id)
    except FileNotFoundError as exc:
        return fail("NOT_FOUND", str(exc), 404)
    config = request.app.state.config
    return ok(
        {
            "formats": export_pkg.availability(spec, config),
            "status": export_pkg.read_status(spec),
            "artifacts": runs_pkg.artifacts(run_id),
            "manifestPath": _manifest_path(spec),
            "jobs": jobs_pkg.list_jobs(run_id=run_id, kind="export"),
        }
    )


@router.post("/runs/{run_id}/exports")
def create_export(run_id: str, payload: ExportPayload, request: Request):
    try:
        spec = runs_pkg.load(run_id)
    except FileNotFoundError as exc:
        return fail("NOT_FOUND", str(exc), 404)
    if spec.status != "done":
        return fail("RUN_NOT_DONE", f"run 尚未完成（{spec.status}），无法导出", 409)

    formats = [f for f in payload.formats if f in export_pkg.FORMATS]
    if not formats:
        return fail("BAD_REQUEST", f"formats 必须包含 {list(export_pkg.FORMATS)} 之一", 422)

    missing = [f for f in formats if not _available(spec, request, f)]
    if len(missing) == len(formats):
        return fail("EXPORT_UNAVAILABLE", f"没有可用格式: {missing}", 409)

    config = request.app.state.config
    bus = request.app.state.bus
    cmd = export_pkg.export_cmd(spec, config, formats)
    runner = ProcessRunner()
    job = jobs_pkg.start_job(kind="export", run_id=run_id, formats=formats)
    job_id = job["jobId"]
    with _RUNNERS_LOCK:
        _RUNNERS[job_id] = runner

    def emit(event: dict) -> None:
        bus.publish(run_id, {**event, "scope": "export", "jobId": job_id})
        if event.get("t") in {"done", "error"}:
            runs_pkg.append_log(run_id, f"[export] {event.get('t')}: {event.get('message', '')}")

    def work() -> None:
        try:
            result = runner.run(
                cmd["argv"],
                cwd=cmd["cwd"],
                env={**cmd["env"]},
                on_event=emit,
                on_log=lambda line: runs_pkg.append_log(run_id, line),
            )
            if runner.cancelled or result.cancelled:
                jobs_pkg.finish_job(job_id, state="cancelled", error="用户取消")
                return
            if result.code != 0 and result.error is None:
                message = f"导出子进程退出码 {result.code}"
                emit({"t": "error", "code": "EXPORT", "message": message})
                jobs_pkg.finish_job(job_id, state="failed", error=message)
                return
            jobs_pkg.update_job(job_id, files=_exported_files(spec, formats))
            jobs_pkg.finish_job(job_id, state="done")
        except Exception as exc:  # noqa: BLE001
            message = f"{type(exc).__name__}: {exc}"
            emit({"t": "error", "code": "EXPORT", "message": message})
            jobs_pkg.finish_job(job_id, state="failed", error=message)
        finally:
            with _RUNNERS_LOCK:
                _RUNNERS.pop(job_id, None)

    thread = threading.Thread(target=work, name=f"export-{job_id}", daemon=True)
    thread.start()
    return ok({"runId": run_id, "formats": formats, "started": True, "jobId": job_id})


@router.get("/runs/{run_id}/manifest")
def get_manifest(run_id: str, request: Request):
    try:
        spec = runs_pkg.load(run_id)
        task = tasks_pkg.get(spec.task_id)
    except FileNotFoundError as exc:
        return fail("NOT_FOUND", str(exc), 404)
    try:
        manifest = publish_pkg.build_manifest(spec, task)
    except Exception as exc:  # noqa: BLE001
        return fail("MANIFEST_FAILED", f"{type(exc).__name__}: {exc}", 400)
    problems = publish_pkg.verify_manifest(manifest, spec.dir())
    return ok({"manifest": manifest, "problems": problems})


@router.post("/runs/{run_id}/archive")
def create_archive(run_id: str, request: Request):
    try:
        spec = runs_pkg.load(run_id)
        task = tasks_pkg.get(spec.task_id)
    except FileNotFoundError as exc:
        return fail("NOT_FOUND", str(exc), 404)
    try:
        publish_pkg.write_manifest(spec, task)
        result = publish_pkg.build_archive(spec, task)
    except Exception as exc:  # noqa: BLE001
        return fail("ARCHIVE_FAILED", f"{type(exc).__name__}: {exc}", 400)
    result.pop("manifest", None)
    return ok(result)


# --------------------------------------------------------------------------- #
@router.post("/runs/{run_id}/publish")
def publish(run_id: str, payload: PublishPayload, request: Request):
    try:
        spec = runs_pkg.load(run_id)
        task = tasks_pkg.get(spec.task_id)
    except FileNotFoundError as exc:
        return fail("NOT_FOUND", str(exc), 404)

    import os

    token = os.environ.get(payload.tokenEnv)
    if not token:
        return fail("NO_TOKEN", f"环境变量 {payload.tokenEnv} 未设置（token 只从环境变量读取）", 400)

    try:
        manifest = publish_pkg.build_manifest(spec, task, version=payload.version)
    except Exception as exc:  # noqa: BLE001
        return fail("MANIFEST_FAILED", f"{type(exc).__name__}: {exc}", 400)

    problems = publish_pkg.verify_manifest(manifest, spec.dir())
    if problems:
        return fail("MANIFEST_INVALID", "发布前校验未通过", 422, {"problems": problems})

    # 发布门禁只看 holdout + 泛化集，不再让训练集回测的 in-sample 分数一路绿灯。
    release_gate = manifest.get("release_gate") or {}
    if not payload.force and not release_gate.get("passed"):
        failed = release_gate.get("failed") or ["缺少三段评测报告（split_version < 2）"]
        return fail(
            "RELEASE_GATE_BLOCKED",
            "未通过发布门禁：" + "、".join(str(x) for x in failed),
            422,
            {
                "failed": failed,
                "evaluatedSegments": manifest.get("evaluated_segments", []),
                "hint": "补齐 holdout / 泛化集并达标后再发布；确需发布实验产物可传 force=true",
            },
        )

    publish_pkg.write_manifest(spec, task, version=payload.version)
    job = jobs_pkg.start_job(
        kind="publish",
        run_id=run_id,
        job_id=f"pub-{run_id}-{int(time.time())}",
        target=payload.target,
        repo=payload.repo,
    )
    job_id = job["jobId"]
    bus = request.app.state.bus

    def work() -> None:
        module = publish_pkg.huggingface if payload.target == "huggingface" else publish_pkg.modelscope
        try:
            result = module.upload(
                manifest,
                spec.dir(),
                payload.repo,
                token,
                private=payload.private,
                progress=lambda event: bus.publish(run_id, {**event, "scope": "publish", "jobId": job_id}),
                should_stop=lambda: jobs_pkg.is_cancelled(job_id),
            )
            jobs_pkg.update_job(job_id, url=result.get("url"), uploaded=result.get("uploaded", []),
                                skipped=result.get("skipped", []))
            jobs_pkg.finish_job(job_id, state="done")
            bus.publish(run_id, {"t": "done", "stage": "publish", "url": result["url"], "scope": "publish", "jobId": job_id})
            runs_pkg.append_log(run_id, f"[publish] {payload.target} → {result['url']}")
        except Exception as exc:  # noqa: BLE001
            message = f"{type(exc).__name__}: {exc}"
            if jobs_pkg.is_cancelled(job_id):
                bus.publish(run_id, {"t": "warn", "id": "publish.cancelled", "message": "发布已取消", "scope": "publish"})
                runs_pkg.append_log(run_id, "[publish] 已取消")
                return
            jobs_pkg.finish_job(job_id, state="failed", error=message)
            bus.publish(run_id, {"t": "error", "code": "PUBLISH", "message": message, "scope": "publish", "jobId": job_id})
            runs_pkg.append_log(run_id, f"[publish] 失败: {message}")
            traceback.print_exc()

    threading.Thread(target=work, name=f"publish-{job_id}", daemon=True).start()
    return ok({"jobId": job_id, "target": payload.target, "repo": payload.repo})


@router.get("/publish/{job_id}")
def publish_status(job_id: str):
    job = jobs_pkg.get_job(job_id)
    if job is None:
        return fail("NOT_FOUND", f"作业不存在: {job_id}", 404)
    return ok(job)


@router.get("/publish")
def list_publish(runId: str | None = None, kind: str | None = None, limit: int = 100):
    return ok({"jobs": jobs_pkg.list_jobs(run_id=runId, kind=kind, limit=limit)})


@router.post("/publish/{job_id}/cancel")
def cancel_job(job_id: str):
    """取消导出/发布作业：导出杀子进程树，发布在下一个文件前中断。"""
    job = jobs_pkg.get_job(job_id)
    if job is None:
        return fail("NOT_FOUND", f"作业不存在: {job_id}", 404)
    if job.get("state") in {"done", "failed", "cancelled"}:
        return fail("NOT_RUNNING", f"作业已结束（{job.get('state')}）", 409)
    jobs_pkg.cancel_job(job_id)
    with _RUNNERS_LOCK:
        runner = _RUNNERS.get(job_id)
    if runner is not None:
        runner.cancel()
    return ok({"jobId": job_id, "state": "cancelled"})


# --------------------------------------------------------------------------- #
def _manifest_path(spec) -> str | None:
    path = spec.dir() / "exports" / "manifest.json"
    return str(path) if path.exists() else None


def _available(spec, request: Request, fmt: str) -> bool:
    for item in export_pkg.availability(spec, request.app.state.config):
        if item["format"] == fmt:
            return bool(item["available"])
    return False


def _exported_files(spec, formats: list[str]) -> list[dict]:
    out: list[dict] = []
    root = spec.dir()
    for fmt in formats:
        for candidate in _FORMAT_PATHS.get(fmt, []):
            path = root / candidate
            if path.is_file():
                out.append({"format": fmt, "path": candidate, "bytes": path.stat().st_size})
            elif path.is_dir():
                for child in path.rglob("*"):
                    if child.is_file():
                        out.append(
                            {
                                "format": fmt,
                                "path": str(child.relative_to(root)).replace("\\", "/"),
                                "bytes": child.stat().st_size,
                            }
                        )
    return out


_FORMAT_PATHS: dict[str, list[str]] = {
    "lora": ["lora.pth", "adapter", "adapter_model.safetensors"],
    "merged": ["merged"],
    "gguf": ["gguf"],
    "ollama": ["ollama"],
}
