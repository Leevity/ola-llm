"""审核队列：LLM 合成样本先落盘，人工接受后才进入训练集。"""

from __future__ import annotations

import json
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path

from .. import paths
from ..data import conversation_key, label_key, read_jsonl, target_call, user_text, write_jsonl
from ..spec import TaskSpec

QUEUE_FILE = "queue.jsonl"
STATUSES = ("pending", "accepted", "rejected", "edited")


@dataclass
class ReviewItem:
    id: str
    source: str
    status: str
    text: str
    intent: str
    arguments: dict = field(default_factory=dict)
    row: dict = field(default_factory=dict)
    created_at: str = field(default_factory=lambda: datetime.now().astimezone().isoformat(timespec="seconds"))
    note: str = ""

    @classmethod
    def from_row(cls, row: dict, source: str) -> "ReviewItem":
        call = target_call(row["conversations"]) or {}
        return cls(
            id=uuid.uuid4().hex[:12],
            source=source,
            status="pending",
            text=user_text(row["conversations"]),
            intent=call.get("name") or "",
            arguments=call.get("arguments") or {},
            row=row,
        )


def review_dir(task: TaskSpec) -> Path:
    return task.dir() / "review"


def queue_path(task: TaskSpec) -> Path:
    return review_dir(task) / QUEUE_FILE


def load_queue(task: TaskSpec) -> list[ReviewItem]:
    path = queue_path(task)
    if not path.exists():
        return []
    items: list[ReviewItem] = []
    for raw in read_jsonl(path):
        try:
            items.append(ReviewItem(**raw))
        except TypeError:
            continue
    return items


def save_queue(task: TaskSpec, items: list[ReviewItem]) -> None:
    path = queue_path(task)
    path.parent.mkdir(parents=True, exist_ok=True)
    write_jsonl(path, (asdict(i) for i in items))


def add_candidates(task: TaskSpec, rows: list[dict], source: str = "llm", skip_texts: set[str] | None = None) -> int:
    """把新样本加入队列（同句去重，已在队列里的不重复加）。"""
    items = load_queue(task)
    seen = {i.text for i in items}
    seen |= skip_texts or set()
    added = 0
    for row in rows:
        item = ReviewItem.from_row(row, source)
        if item.text in seen:
            continue
        seen.add(item.text)
        items.append(item)
        added += 1
    save_queue(task, items)
    return added


def queue_stats(task: TaskSpec) -> dict:
    stats = {s: 0 for s in STATUSES}
    per_intent: dict[str, int] = {}
    for item in load_queue(task):
        stats[item.status] = stats.get(item.status, 0) + 1
        if item.status == "pending":
            per_intent[item.intent] = per_intent.get(item.intent, 0) + 1
    stats["total"] = sum(stats[s] for s in STATUSES)
    stats["pending_per_intent"] = dict(sorted(per_intent.items(), key=lambda kv: -kv[1]))
    return stats


def apply_decisions(
    task: TaskSpec,
    accept: list[str] | None = None,
    reject: list[str] | None = None,
    edits: list[dict] | None = None,
) -> dict:
    """应用审核决定，并把 accepted 样本并入 ``tasks/<id>/dataset.jsonl``。

    接收后做数据卫生：同句样本若也在 ``holdout.jsonl`` / ``generalization.jsonl`` 里，
    从这两份评测文件删掉，否则留出集会变成「训练过的东西」，指标虚高。
    """
    from .split import remove_from_holdout
    from .writer import merge_rows, write_dataset

    accept = accept or []
    reject = reject or []
    edits = edits or []
    items = load_queue(task)
    by_id = {i.id: i for i in items}
    missing = [i for i in (accept + reject + [e.get("id") for e in edits]) if i and i not in by_id]
    if missing:
        raise ValueError(f"审核项不存在: {missing[:3]}")

    for item_id in accept:
        by_id[item_id].status = "accepted"
    for item_id in reject:
        by_id[item_id].status = "rejected"
    for edit in edits:
        item = by_id[edit["id"]]
        arguments = edit.get("arguments", item.arguments)
        if isinstance(arguments, str):
            arguments = json.loads(arguments or "{}")
        intent = edit.get("intent", item.intent)
        from .template import make_row

        item.row = make_row(
            task.system_prompt(), task.tools(), edit.get("text", item.text), intent, arguments, task.kind
        )
        item.text = edit.get("text", item.text)
        item.intent = intent
        item.arguments = arguments
        item.status = "accepted"
        item.note = "edited"

    # 保持队列里 accepted 项的顺序，稳定可复现
    accepted_rows = [i.row for i in items if i.status == "accepted"]
    dataset_path = task.dir() / "dataset.jsonl"
    base_rows = read_jsonl(dataset_path) if dataset_path.exists() else []
    merged, dedup = merge_rows(base_rows + accepted_rows)
    write_dataset(task, merged)
    save_queue(task, items)

    # 数据卫生：接收的句子不能再出现在评测集里
    accepted_texts = {
        conversation_key(i.row["conversations"]) for i in items if i.status == "accepted" and i.row
    }
    holdout_removed = remove_from_holdout(task, accepted_texts)
    generalization_removed = _remove_from_generalization(task, accepted_texts)

    return {
        "accepted": len(accept) + len(edits),
        "rejected": len(reject),
        "dataset_rows": len(merged),
        "deduplicated": dedup,
        "holdout_removed": holdout_removed,
        "generalization_removed": generalization_removed,
    }


def _remove_from_generalization(task: TaskSpec, texts: set[str]) -> int:
    from .generalize import remove_from_generalization

    try:
        return remove_from_generalization(task, texts)
    except Exception:  # noqa: BLE001 - 泛化集损坏不该挡住审核
        return 0


def dataset_rows(task: TaskSpec) -> list[dict]:
    path = task.dir() / "dataset.jsonl"
    return read_jsonl(path) if path.exists() else []


def dedupe_key(row: dict) -> tuple[str, str]:
    return conversation_key(row["conversations"]), label_key(row["conversations"])


def available_targets(task: TaskSpec) -> list[str]:
    return task.tool_names()
