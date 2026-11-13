"""维护任务：清理临时数据。

``POST /api/datasets/check`` 会给没有任务的数据集造一个 ``tasks/adhoc-<digest>/``
（只放 system.txt / tools.json），从不删除就会越积越多。这里按「无 task.yaml、
不被任何 run 引用、mtime 早于阈值」三个条件一起判断，避免删掉刚生成的那份。
"""

from __future__ import annotations

import shutil
import time
from pathlib import Path

from . import paths, runs as runs_pkg

ADHOC_PREFIX = "adhoc-"
DEFAULT_MAX_AGE_DAYS = 7


def adhoc_dirs() -> list[Path]:
    root = paths.tasks_dir()
    if not root.exists():
        return []
    return sorted(p for p in root.iterdir() if p.is_dir() and p.name.startswith(ADHOC_PREFIX))


def referenced_task_ids() -> set[str]:
    return {spec.task_id for spec in runs_pkg.list_runs()}


def gc_adhoc(*, max_age_days: float = DEFAULT_MAX_AGE_DAYS, dry_run: bool = False) -> dict:
    """删掉过期的临时任务目录，返回 ``{removed, bytes, skipped, ids}``。"""
    cutoff = time.time() - max_age_days * 86400
    referenced = referenced_task_ids()
    removed: list[str] = []
    skipped: list[str] = []
    freed = 0

    for folder in adhoc_dirs():
        if paths.task_yaml(folder.name).exists():
            skipped.append(folder.name)  # 被固化成了正式任务
            continue
        if folder.name in referenced:
            skipped.append(folder.name)  # 有 run 指向它
            continue
        try:
            mtime = folder.stat().st_mtime
        except OSError:
            continue
        if mtime > cutoff:
            skipped.append(folder.name)
            continue
        size = _dir_size(folder)
        if not dry_run:
            shutil.rmtree(folder, ignore_errors=True)
        removed.append(folder.name)
        freed += size

    return {
        "removed": len(removed),
        "bytes": freed,
        "skipped": len(skipped),
        "ids": removed[:20],
        "dryRun": dry_run,
        "maxAgeDays": max_age_days,
    }


def _dir_size(path: Path) -> int:
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file())
