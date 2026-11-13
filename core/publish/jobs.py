"""导出 / 发布作业的持久化：``HOME/exports/jobs.json``。

为什么要落盘：上传动辄几分钟，服务一重启内存字典就没了，UI 会显示「没有作业」，
而实际上远端已经传了一半。落盘后刷新页面、甚至重启进程都还能看到历史与失败的作业，
取消状态（``cancelled``）也不会被下一次写回覆盖。

并发写入用「临时文件 + os.replace」保证原子性；同一进程内用一把模块级锁串行。
"""

from __future__ import annotations

import json
import os
import threading
import time
from pathlib import Path

from .. import paths

JOBS_FILE = "jobs.json"
MAX_JOBS = 200
KINDS = ("export", "publish")
STATES = ("queued", "running", "done", "failed", "cancelled")

_LOCK = threading.RLock()


def jobs_path() -> Path:
    return paths.exports_dir() / JOBS_FILE


def load_jobs() -> list[dict]:
    path = jobs_path()
    if not path.exists():
        return []
    with _LOCK:
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            return []
    if not isinstance(data, list):
        return []
    return [item for item in data if isinstance(item, dict) and item.get("jobId")]


def save_jobs(jobs: list[dict]) -> None:
    path = jobs_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    ordered = sorted(jobs, key=lambda j: j.get("startedAt") or 0, reverse=True)[:MAX_JOBS]
    tmp = path.with_suffix(".tmp")
    with _LOCK:
        tmp.write_text(json.dumps(ordered, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp, path)


def get_job(job_id: str) -> dict | None:
    for job in load_jobs():
        if job.get("jobId") == job_id:
            return job
    return None


def list_jobs(run_id: str | None = None, kind: str | None = None, limit: int = 100) -> list[dict]:
    jobs = load_jobs()
    if run_id:
        jobs = [j for j in jobs if j.get("runId") == run_id]
    if kind:
        jobs = [j for j in jobs if j.get("kind") == kind]
    return jobs[:limit]


def start_job(
    *,
    kind: str,
    run_id: str,
    job_id: str | None = None,
    target: str | None = None,
    repo: str | None = None,
    formats: list[str] | None = None,
    extra: dict | None = None,
) -> dict:
    """登记一个新作业（``state=running``）。同 id 重复登记即覆盖，便于重试。"""
    job = {
        "jobId": job_id or f"{kind}-{run_id}-{int(time.time() * 1000)}",
        "kind": kind,
        "runId": run_id,
        "state": "running",
        "target": target,
        "repo": repo,
        "formats": formats or [],
        "uploaded": [],
        "skipped": [],
        "files": [],
        "url": None,
        "error": None,
        "startedAt": time.time(),
        "endedAt": None,
        **(extra or {}),
    }
    jobs = [j for j in load_jobs() if j.get("jobId") != job["jobId"]]
    jobs.append(job)
    save_jobs(jobs)
    return job


def update_job(job_id: str, **fields) -> dict | None:
    jobs = load_jobs()
    found = None
    for job in jobs:
        if job.get("jobId") == job_id:
            # 已取消的作业不允许被晚到的回调翻回 done/failed
            if job.get("state") == "cancelled" and fields.get("state") in (None, "running", "done"):
                fields = {k: v for k, v in fields.items() if k != "state"}
            job.update(fields)
            if job.get("state") in {"done", "failed", "cancelled"} and not job.get("endedAt"):
                job["endedAt"] = time.time()
            found = job
            break
    if found is not None:
        save_jobs(jobs)
    return found


def finish_job(job_id: str, *, state: str, error: str | None = None, **fields) -> dict | None:
    return update_job(job_id, state=state, error=error, **fields)


def cancel_job(job_id: str, *, reason: str = "用户取消") -> dict | None:
    """标记取消；真正中断由调用方持有的 ``ProcessRunner`` / ``should_stop`` 完成。"""
    job = get_job(job_id)
    if job is None:
        return None
    if job.get("state") in {"done", "failed", "cancelled"}:
        return job
    return update_job(job_id, state="cancelled", error=reason, endedAt=time.time())


def is_cancelled(job_id: str) -> bool:
    job = get_job(job_id)
    return bool(job and job.get("state") == "cancelled")


def prune_jobs(keep: int = MAX_JOBS) -> int:
    jobs = load_jobs()
    if len(jobs) <= keep:
        return 0
    removed = len(jobs) - keep
    save_jobs(jobs[:keep])
    return removed
