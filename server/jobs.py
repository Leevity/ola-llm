"""作业队列：单 GPU 串行执行（并发度 1），其余 run 真排队。

状态真相仍是 ``run.yaml`` 的 ``queued``；这里只保存内存里的执行者与队列顺序。
取消排队中的 run 直接落 ``cancelled``（``queued → cancelled`` 是合法转移），
取消执行中的 run 则是杀掉整棵进程树。
"""

from __future__ import annotations

import asyncio
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from core import paths, runs as runs_pkg, tasks as tasks_pkg
from core.config import StudioConfig
from core.services import RunConflict, RunPipeline, create_run
from core.spec import RunSpec

from .db import Index
from .events import EventBus, load_events


class QueueFull(Exception):
    """排队已满（``max_queue``）；API 翻译成 429 QUEUE_FULL。"""

    def __init__(self, size: int):
        super().__init__(f"排队已满（{size} 条）")
        self.size = size


class JobManager:
    def __init__(self, config: StudioConfig, index: Index, bus: EventBus) -> None:
        self.config = config
        self.index = index
        self.bus = bus
        self._lock = threading.RLock()
        self._executor = ThreadPoolExecutor(max_workers=max(1, config.max_workers), thread_name_prefix="run")
        self._loop: asyncio.AbstractEventLoop | None = None
        self._pipelines: dict[str, RunPipeline] = {}
        self._futures: dict[str, Any] = {}
        self._queue: list[str] = []
        # 排队中的 run 是否要「续训」而不是重跑：排队会丢掉调用栈，只能记在这里
        self._resume: set[str] = set()

    # -- 生命周期 ---------------------------------------------------------- #
    def start(self) -> None:
        self._loop = asyncio.get_running_loop()

    async def shutdown(self) -> None:
        for pipeline in list(self._pipelines.values()):
            pipeline.cancel()
        self._executor.shutdown(wait=False, cancel_futures=True)

    def recover(self) -> None:
        """启动时：``queued`` 重新入队（按创建时间），运行中的标 failed(INTERRUPTED)。"""
        queued: list[RunSpec] = []
        for spec in runs_pkg.list_runs():
            if spec.status == "queued":
                queued.append(spec)
            elif spec.status in {"preparing", "training", "evaluating"}:
                spec.status = "failed"
                spec.error = {"code": "INTERRUPTED", "message": "服务重启中断，可手动续训"}
                spec.save()
                runs_pkg.append_log(spec.run_id, "[recover] 服务重启：标记为 failed(interrupted)")
            self.index.upsert(spec)
            self.bus.seed(spec.run_id, load_events(spec.run_id))

        # 老 → 新，保持原来的先后顺序
        for spec in sorted(queued, key=lambda s: s.created_at):
            with self._lock:
                self._queue.append(spec.run_id)
        # 关键：恢复出来的队列必须有人拉起。以前只在 work() 的 finally 里 _pump()，
        # 若重启时只有排队 run（没有正在跑的），队列会永久僵死，新提交也解不开。
        # 仅在服务已 start（有事件循环）时拉起，CLI/单测直接调 recover 只恢复状态。
        if self._loop is not None:
            self._pump()

    # -- 状态 -------------------------------------------------------------- #
    def active(self) -> dict | None:
        with self._lock:
            for run_id, pipeline in self._pipelines.items():
                try:
                    spec = runs_pkg.load(run_id)
                except FileNotFoundError:
                    continue
                if spec.status in {"preparing", "training", "evaluating"}:
                    return {"runId": run_id, "status": spec.status}
        return None

    def is_running(self, run_id: str) -> bool:
        with self._lock:
            pipeline = self._pipelines.get(run_id)
        return pipeline is not None

    def queue(self) -> list[dict]:
        """排队快照，``position`` 从 1 开始（1 = 下一个开跑）。"""
        with self._lock:
            items = list(self._queue)
        out: list[dict] = []
        for position, run_id in enumerate(items, start=1):
            try:
                spec = runs_pkg.load(run_id)
            except FileNotFoundError:
                continue
            out.append(
                {
                    "runId": run_id,
                    "position": position,
                    "taskId": spec.task_id,
                    "createdAt": spec.created_at,
                }
            )
        return out

    def position(self, run_id: str) -> int | None:
        with self._lock:
            try:
                return self._queue.index(run_id) + 1
            except ValueError:
                return None

    # -- 启动 / 取消 -------------------------------------------------------- #
    def submit(
        self,
        task: tasks_pkg.TaskSpec,
        *,
        base: Any = None,
        hyperparams: dict | None = None,
        dataset: str | Path | None = None,
        resume_run: str | None = None,
    ) -> dict:
        if resume_run:
            spec = runs_pkg.load(resume_run)
            if spec.status in {"training", "evaluating", "preparing"}:
                raise RunConflict(spec.run_id)
            task = tasks_pkg.get(spec.task_id)
            # 续训也排队：一次只让一个进程占卡
            self._enqueue(spec.run_id, task, resume=True)
            return {
                "reused": False,
                "runId": spec.run_id,
                "status": runs_pkg.load(spec.run_id).status,
                "queued": self.position(spec.run_id) is not None,
                "position": self.position(spec.run_id),
            }

        spec, _report = create_run(
            task,
            base=base,
            hyperparams=hyperparams,
            dataset=dataset,
            config=self.config,
            queue_ok=True,
        )
        if spec.status == "done":
            return {"reused": True, "runId": spec.run_id, "status": spec.status}

        self._enqueue(spec.run_id, task, resume=False)
        position = self.position(spec.run_id)
        return {
            "reused": False,
            "runId": spec.run_id,
            "status": runs_pkg.load(spec.run_id).status,
            "queued": position is not None,
            "position": position,
        }

    def cancel(self, run_id: str) -> dict:
        with self._lock:
            queued = run_id in self._queue
            if queued:
                self._queue.remove(run_id)
            pipeline = self._pipelines.get(run_id)
        if queued and pipeline is None:
            spec = runs_pkg.load(run_id)
            runs_pkg.set_status(spec, "cancelled")
            self.index.upsert(spec)
            runs_pkg.append_log(run_id, "[cancel] 已取消排队")
            self.bus.publish(run_id, {"t": "stage", "stage": "cancelled", "run_id": run_id})
            return {"runId": run_id, "cancelled": True, "wasQueued": True}
        if pipeline is None:
            raise KeyError(f"run 未在运行: {run_id}")
        pipeline.cancel()
        runs_pkg.append_log(run_id, "[cancel] 收到取消请求")
        return {"runId": run_id, "cancelled": True, "wasQueued": False}

    # -- 内部 -------------------------------------------------------------- #
    def _enqueue(self, run_id: str, task: tasks_pkg.TaskSpec, *, resume: bool) -> None:
        # 防御：队列里有人却没人执行（恢复失败 / 意外中断）时先拉起，避免新 run 排队后永远不动
        with self._lock:
            stale = self._loop is not None and bool(self._queue) and not self._pipelines
        if stale:
            self._pump()
        with self._lock:
            busy = any(
                True
                for rid, _ in self._pipelines.items()
                if rid != run_id
            )
            if busy or self._queue:
                if len(self._queue) >= max(0, self.config.max_queue):
                    # 新 run 已落盘（queued），排队满时把它标失败，避免留下永远不跑的 run
                    spec = runs_pkg.load(run_id)
                    spec.status = "failed"
                    spec.error = {"code": "QUEUE_FULL", "message": f"排队已满（{self.config.max_queue} 条）"}
                    spec.save()
                    self.index.upsert(spec)
                    raise QueueFull(self.config.max_queue)
                if run_id not in self._queue:
                    self._queue.append(run_id)
                if resume:
                    self._resume.add(run_id)
                else:
                    self._resume.discard(run_id)
                spec = runs_pkg.load(run_id)
                if spec.status != "queued":
                    runs_pkg.set_status(spec, "queued") if spec.status in {
                        "done",
                        "failed",
                        "cancelled",
                    } else setattr(spec, "status", "queued")
                    spec.save()
                self.index.upsert(spec)
                self.bus.publish(run_id, {"t": "stage", "stage": "queued", "run_id": run_id})
                return
        self._start(run_id, task, resume=resume)

    def _start(self, run_id: str, task: tasks_pkg.TaskSpec, *, resume: bool) -> None:
        assert self._loop is not None, "JobManager.start() 必须先调用"
        loop = self._loop
        spec = runs_pkg.load(run_id)

        def emit(event: dict) -> None:
            self.bus.publish_threadsafe(spec.run_id, event, loop)
            if event.get("t") in {"stage", "done", "error", "epoch"}:
                self._refresh(spec.run_id)

        def log(line: str) -> None:
            self.bus.publish_threadsafe(spec.run_id, {"t": "log", "line": line}, loop)

        pipeline = RunPipeline(spec, task, config=self.config, emit=emit, log=log)
        with self._lock:
            self._pipelines[spec.run_id] = pipeline
        self.index.upsert(spec)
        self.bus.publish(spec.run_id, {"t": "stage", "stage": spec.status, "run_id": spec.run_id})

        def work() -> None:
            try:
                pipeline.execute(resume=resume)
            except Exception:  # noqa: BLE001
                self.bus.publish_threadsafe(
                    spec.run_id,
                    {"t": "error", "code": "JOB", "message": traceback.format_exc()[-800:]},
                    loop,
                )
            finally:
                with self._lock:
                    self._pipelines.pop(spec.run_id, None)
                self.bus.publish_threadsafe(
                    spec.run_id,
                    {"t": "stage", "stage": runs_pkg.load(spec.run_id).status},
                    loop,
                )
                self._refresh(spec.run_id)
                self._pump()

        self._futures[spec.run_id] = self._executor.submit(work)

    def _pump(self) -> None:
        """队列非空且当前没有执行者时，拉起下一个。"""
        while True:
            with self._lock:
                if self._pipelines:
                    return
                if not self._queue:
                    return
                run_id = self._queue.pop(0)
            try:
                spec = runs_pkg.load(run_id)
                task = tasks_pkg.get(spec.task_id)
            except FileNotFoundError as exc:
                try:
                    runs_pkg.append_log(run_id, f"[queue] 跳过：{exc}")
                except OSError:
                    pass
                continue
            if spec.status != "queued":
                continue
            with self._lock:
                resume = run_id in self._resume
                self._resume.discard(run_id)
            self._start(run_id, task, resume=resume)
            return

    def _refresh(self, run_id: str) -> None:
        try:
            spec = runs_pkg.load(run_id)
        except FileNotFoundError:
            return
        self.index.upsert(spec)

    # -- CLI/测试用：同步等待 ----------------------------------------------- #
    def wait(self, run_id: str, timeout: float = 3600) -> RunSpec:
        started = time.time()
        while time.time() - started < timeout:
            spec = runs_pkg.load(run_id)
            if spec.status in {"done", "failed", "cancelled"}:
                return spec
            time.sleep(0.5)
        raise TimeoutError(f"run {run_id} 未在 {timeout}s 内结束")
