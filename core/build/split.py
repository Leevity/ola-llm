"""训练集 / 留出集切分（holdout）。

回测如果用的是「全部训练集」，指标一定虚高。这里按标签分层抽一小块出来，
只在评测时用、不参与训练；切分完全确定（同 ``rows + ratio + seed`` → 同一结果），
所以重复 build 不会让数据集漂移。

保护规则：每个意图至少留 ``min_train_per_intent`` 条在训练集里；同时每个可切分的
意图**至少切 ``min_holdout_per_intent`` 条**。旧实现用 ``int(count * ratio)`` 且要求
``min_train_per_intent=4``，在 51 类 × 3~17 条的数据上退化成「只有 ≥10 条的类各切 1 条」
（371 条只切出 12 条、39 类零覆盖），holdout 门禁在统计上完全没有意义。改为向上取整 +
每类下限后，小类也能进留出集，且训练集仍不会被抽空。
"""

from __future__ import annotations

import math
import random
from collections import defaultdict
from pathlib import Path

from ..data import conversation_key, read_jsonl, target_call, target_label, to_disk_row, write_jsonl
from ..spec import TaskSpec

HOLDOUT_FILE = "holdout.jsonl"


def row_label(row: dict) -> str:
    call = target_call(row["conversations"])
    if call and call.get("name"):
        return str(call["name"])
    return target_label(row["conversations"]) or "(content)"


def split_rows(
    rows: list[dict],
    ratio: float = 0.1,
    seed: int = 42,
    min_train_per_intent: int = 2,
    min_holdout_per_intent: int = 2,
) -> tuple[list[dict], list[dict]]:
    """按标签分层切出 holdout，返回 ``(train, holdout)``；两侧都保持原始顺序。"""
    if not rows or ratio <= 0:
        return list(rows), []

    groups: dict[str, list[int]] = defaultdict(list)
    for index, row in enumerate(rows):
        groups[row_label(row)].append(index)

    holdout_indices: set[int] = set()
    for label in sorted(groups, key=str):
        indices = groups[label]
        count = len(indices)
        cap = count - min_train_per_intent
        if cap <= 0:
            continue
        take = min(max(min_holdout_per_intent, math.ceil(count * ratio)), cap)
        if take <= 0:
            continue
        shuffled = list(indices)
        random.Random(f"{seed}:{label}").shuffle(shuffled)
        holdout_indices.update(shuffled[:take])

    train = [row for index, row in enumerate(rows) if index not in holdout_indices]
    holdout = [row for index, row in enumerate(rows) if index in holdout_indices]
    return train, holdout


def holdout_path(task: TaskSpec) -> Path:
    return task.dir() / HOLDOUT_FILE


def write_holdout(task: TaskSpec, rows: list[dict]) -> Path:
    path = holdout_path(task)
    write_jsonl(path, (to_disk_row(row["conversations"]) for row in rows))
    return path


def read_holdout(task: TaskSpec) -> list[dict]:
    path = holdout_path(task)
    return read_jsonl(path) if path.exists() else []


def holdout_texts(task: TaskSpec) -> set[str]:
    return {conversation_key(row["conversations"]) for row in read_holdout(task)}


def remove_from_holdout(task: TaskSpec, texts: set[str]) -> int:
    """从 holdout 删掉给定文本（审核接收了同句样本时做数据卫生），返回删除条数。"""
    if not texts:
        return 0
    rows = read_holdout(task)
    if not rows:
        return 0
    kept = [row for row in rows if conversation_key(row["conversations"]) not in texts]
    removed = len(rows) - len(kept)
    if removed:
        write_holdout(task, kept)
    return removed
