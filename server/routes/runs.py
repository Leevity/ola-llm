"""训练 run：创建 / 列表 / 详情 / 取消 / 续训 / 删除 / SSE 事件 / 日志分页。"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

from fastapi import APIRouter, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from core import paths, runs as runs_pkg, tasks as tasks_pkg
from core.engines.convert.export import availability

from ._helpers import fail, ok
from .tasks import _tokenizer

router = APIRouter(tags=["runs"])

HEARTBEAT_S = 15.0


class RunPayload(BaseModel):
    taskId: str
    base: str | dict | None = None
    hyperparams: dict | None = None
    dataset: str | None = None
    force: bool = False


class ResumePayload(BaseModel):
    fromResume: bool = True


class InferPayload(BaseModel):
    prompt: str
    maxNewTokens: int = 96
    temperature: float = 0.0
    topP: float = 0.95
    topK: int = 50


# --------------------------------------------------------------------------- #
@router.get("/runs/compare")
def compare_runs(a: str, b: str):
    """两条 done run 的对比。必须注册在 ``/runs/{run_id}`` 之前，否则 compare 会被当成 run_id。"""
    from core.compare import compare

    try:
        spec_a = runs_pkg.load(a)
        spec_b = runs_pkg.load(b)
    except FileNotFoundError as exc:
        return fail("NOT_FOUND", str(exc), 404)
    try:
        task = tasks_pkg.get(spec_a.task_id)
    except FileNotFoundError:
        task = None
    return ok(compare(spec_a, spec_b, task))


@router.get("/runs")
def list_runs(request: Request, taskId: str | None = None, status: str | None = None, limit: int = 200):
    index = request.app.state.index
    items = index.query(task_id=taskId, status=status, limit=limit)
    return ok({"runs": items, "active": request.app.state.jobs.active(), "queue": request.app.state.jobs.queue()})


@router.get("/runs/{run_id}")
def get_run(run_id: str):
    try:
        spec = runs_pkg.load(run_id)
    except FileNotFoundError as exc:
        return fail("NOT_FOUND", str(exc), 404)
    health = runs_pkg.read_health(run_id)
    report = runs_pkg.read_eval(run_id)
    return ok(
        {
            "run": spec.model_dump(mode="json"),
            "health": health.model_dump(mode="json") if health else None,
            "eval": report.model_dump(mode="json") if report else None,
            "artifacts": runs_pkg.artifacts(run_id),
            "logSize": _log_size(run_id),
        }
    )


@router.get("/runs/{run_id}/health")
def run_health(run_id: str):
    report = runs_pkg.read_health(run_id)
    if report is None:
        return fail("NOT_FOUND", "该 run 没有体检报告", 404)
    return ok(report.model_dump(mode="json"))


@router.get("/runs/{run_id}/eval")
def run_eval(run_id: str):
    report = runs_pkg.read_eval(run_id)
    if report is None:
        return fail("NOT_FOUND", "该 run 还没有评测报告", 404)
    return ok(report.model_dump(mode="json"))


@router.get("/runs/{run_id}/mistakes")
def run_mistakes(run_id: str):
    """错例概览：能回灌多少条、跳过多少条 backtest 错例。"""
    from core.build.mistakes import mistake_summary

    try:
        spec = runs_pkg.load(run_id)
        task = tasks_pkg.get(spec.task_id)
    except FileNotFoundError as exc:
        return fail("NOT_FOUND", str(exc), 404)
    return ok(mistake_summary(spec, task))


@router.post("/runs/{run_id}/mistakes/requeue")
def requeue_mistakes(run_id: str, request: Request):
    """把留出集/泛化集的错例放进审核队列（不直接改数据集）。"""
    from core.build.mistakes import requeue_mistakes as requeue

    try:
        spec = runs_pkg.load(run_id)
        task = tasks_pkg.get(spec.task_id)
    except FileNotFoundError as exc:
        return fail("NOT_FOUND", str(exc), 404)
    if spec.status != "done":
        return fail("RUN_NOT_DONE", f"run 尚未完成（{spec.status}）", 409)
    try:
        result = requeue(task, spec)
    except Exception as exc:  # noqa: BLE001
        return fail("REQUEUE_FAILED", f"{type(exc).__name__}: {exc}", 400)
    return ok(result)


# --------------------------------------------------------------------------- #
@router.post("/runs")
def create_run(payload: RunPayload, request: Request):
    from core.services import HealthBlocked, RunConflict as CoreConflict
    from server.jobs import QueueFull

    jobs = request.app.state.jobs
    try:
        task = tasks_pkg.get(payload.taskId)
        result = jobs.submit(
            task,
            base=payload.base,
            hyperparams=payload.hyperparams,
            dataset=payload.dataset,
        )
    except QueueFull as exc:
        return fail("QUEUE_FULL", f"排队已满（{exc.size} 条），等前面跑完再提交", 429)
    except HealthBlocked as exc:
        return fail(
            "HEALTH_BLOCKED",
            "体检验证未通过，未创建 run",
            422,
            {"health": exc.report.model_dump(mode="json")},
        )
    except CoreConflict as exc:
        return fail("RUN_CONFLICT", f"已有运行中的 run: {exc.run_id}", 409, {"runId": exc.run_id})
    except FileNotFoundError as exc:
        return fail("NOT_FOUND", str(exc), 404)
    except Exception as exc:  # noqa: BLE001
        return fail("RUN_FAILED", f"{type(exc).__name__}: {exc}", 400)
    return ok(result)


@router.post("/runs/{run_id}/cancel")
def cancel_run(run_id: str, request: Request):
    try:
        result = request.app.state.jobs.cancel(run_id)
    except KeyError as exc:
        return fail("NOT_RUNNING", str(exc), 409)
    return ok(result)


@router.post("/runs/{run_id}/infer")
def infer_run(run_id: str, payload: InferPayload, request: Request):
    """Playground：用这次 run 的 LoRA 跑一句话（每次冷启动一个子进程）。"""
    from core.services import InferError, infer

    try:
        spec = runs_pkg.load(run_id)
        task = tasks_pkg.get(spec.task_id)
    except FileNotFoundError as exc:
        return fail("NOT_FOUND", str(exc), 404)
    if spec.status != "done":
        return fail("RUN_NOT_DONE", f"run 尚未完成（{spec.status}），没有可用的 LoRA", 409)

    active = request.app.state.jobs.active()
    if active is not None:
        return fail(
            "GPU_BUSY",
            f"有 run 正在占用显卡（{active['runId']}），推理会抢显存",
            409,
            {"runId": active["runId"]},
        )
    try:
        result = infer(
            spec,
            task,
            payload.prompt,
            config=request.app.state.config,
            max_new_tokens=payload.maxNewTokens,
            temperature=payload.temperature,
            top_p=payload.topP,
            top_k=payload.topK,
        )
    except InferError as exc:
        status = 504 if exc.code in {"TIMEOUT", "CANCELLED"} else 422
        return fail(exc.code, exc.message, status)
    except Exception as exc:  # noqa: BLE001
        return fail("INFER_FAILED", f"{type(exc).__name__}: {exc}", 500)
    return ok(result)


@router.post("/runs/{run_id}/resume")
def resume_run(run_id: str, payload: ResumePayload, request: Request):
    from core.services import HealthBlocked, RunConflict as CoreConflict

    jobs = request.app.state.jobs
    try:
        spec = runs_pkg.load(run_id)
    except FileNotFoundError as exc:
        return fail("NOT_FOUND", str(exc), 404)
    if spec.status in {"preparing", "training", "evaluating"}:
        return fail("RUN_CONFLICT", "该 run 正在运行", 409, {"runId": run_id})
    resume_path = spec.dir() / ("resume.pt" if spec.engine.name != "minimind" else "resume.pth")
    if not resume_path.exists():
        return fail("NO_RESUME", f"没有可续训的检查点: {resume_path.name}", 422)

    task = tasks_pkg.get(spec.task_id)
    try:
        result = jobs.submit(task, resume_run=run_id)
    except HealthBlocked as exc:
        return fail("HEALTH_BLOCKED", "体检验证未通过", 422, {"health": exc.report.model_dump(mode="json")})
    except CoreConflict as exc:
        return fail("RUN_CONFLICT", f"已有运行中的 run: {exc.run_id}", 409, {"runId": exc.run_id})
    return ok({**result, "resumeFrom": run_id if payload.fromResume else None})


@router.delete("/runs/{run_id}")
def delete_run(run_id: str, request: Request):
    jobs = request.app.state.jobs
    if jobs.is_running(run_id):
        return fail("RUN_ACTIVE", "运行中的 run 不能删除，请先取消", 409)
    try:
        result = runs_pkg.delete(run_id)
    except FileNotFoundError as exc:
        return fail("NOT_FOUND", str(exc), 404)
    except PermissionError as exc:
        return fail("CONFLICT", str(exc), 409)
    request.app.state.index.delete(run_id)
    return ok(result)


# --------------------------------------------------------------------------- #
@router.get("/runs/{run_id}/log")
def run_log(run_id: str, offset: int = 0, limit: int = 200_000):
    try:
        runs_pkg.load(run_id)
    except FileNotFoundError as exc:
        return fail("NOT_FOUND", str(exc), 404)
    return ok(runs_pkg.read_log(run_id, offset=offset, limit=limit))


@router.get("/runs/{run_id}/events")
async def run_events(run_id: str, request: Request):
    """SSE：先补历史（``Last-Event-ID`` 之后），再订阅实时事件。"""
    try:
        runs_pkg.load(run_id)
    except FileNotFoundError as exc:
        return fail("NOT_FOUND", str(exc), 404)

    bus = request.app.state.bus
    last = request.headers.get("last-event-id") or request.query_params.get("lastEventId") or "0"
    try:
        after = int(last)
    except ValueError:
        after = 0

    async def stream():
        queue = bus.subscribe(run_id)
        try:
            history = bus.history(run_id, after=after)
            if not history and after > 0:
                from server.events import load_events

                history = [e for e in load_events(run_id) if int(e.get("seq", 0)) > after]
            sent = after
            for event in history:
                sent = max(sent, int(event.get("seq", 0)))
                yield _sse(event)

            status = runs_pkg.load(run_id).status
            if status in {"done", "failed", "cancelled"}:
                yield _sse({"t": "end", "stage": status, "seq": sent + 1})
                return

            while True:
                if await request.is_disconnected():
                    return
                try:
                    event = await asyncio.wait_for(queue.get(), timeout=HEARTBEAT_S)
                except asyncio.TimeoutError:
                    yield ": ping\n\n"
                    continue
                if int(event.get("seq", 0)) <= sent:
                    continue
                sent = int(event.get("seq", 0))
                yield _sse(event)
                if event.get("t") in {"done", "error"} or event.get("stage") in {
                    "done",
                    "failed",
                    "cancelled",
                }:
                    if event.get("t") == "stage":
                        yield _sse({"t": "end", "stage": event.get("stage"), "seq": sent + 1})
                        return
                    if event.get("t") == "done":
                        return
        finally:
            bus.unsubscribe(run_id, queue)

    return StreamingResponse(
        stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


def _sse(event: dict) -> str:
    seq = event.get("seq", 0)
    return f"id: {seq}\ndata: {json.dumps(event, ensure_ascii=False)}\n\n"


def _log_size(run_id: str) -> int:
    path = paths.run_dir(run_id) / "console.log"
    return path.stat().st_size if path.exists() else 0
