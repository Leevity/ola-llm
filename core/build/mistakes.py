"""错例回灌：把 holdout / generalization 的错例放回审核队列。

为什么不回灌 backtest 的错例：那些句子本来就在训练集里，模型错在训练过的句子上，
要么是数据本身矛盾（体检会 block），要么是欠拟合（该调超参）。只有留出集与泛化集
的错例才是「新的、值得学的说法」。

回灌不直接改 dataset —— 先进审核队列，人工确认后再并入，避免自动把模型
的猜测当成金标准（那是把噪声写进标签）。
"""

from __future__ import annotations

from pathlib import Path

from ..data import arguments_key, normalize_target_arguments, read_jsonl
from ..spec import RunSpec, TaskSpec
from . import review, split

# backtest / holdout / generalization
EVAL_FILES = {"backtest": None, "holdout": "holdout.jsonl", "generalization": "generalization.jsonl"}


def _eval_rows(run: RunSpec) -> list[dict]:
    path = run.dir() / "eval_raw.jsonl"
    if not path.exists():
        return []
    return read_jsonl(path)


def _origin_rows(run: RunSpec, origin: dict | None) -> list[dict]:
    if not origin:
        return []
    name = origin.get("file")
    if not name:
        return []
    path = run.dir() / name
    if not path.exists():
        return []
    return read_jsonl(path)


def is_mistake(item: dict, *, include_param: bool = True) -> bool:
    gt = item.get("gt") or {}
    pred = item.get("pred")
    pred_name = (pred or {}).get("name")
    if pred_name != gt.get("name"):
        return True
    if not include_param:
        return False
    gt_args = normalize_target_arguments(gt.get("arguments") or {})
    if not gt_args:
        return False
    pred_args = normalize_target_arguments((pred or {}).get("arguments") or {})
    return arguments_key(pred_args) != arguments_key(gt_args)


def collect_mistakes(
    run: RunSpec,
    task: TaskSpec,
    *,
    kinds: tuple[str, ...] = ("holdout", "generalization"),
    include_param: bool = True,
    limit: int = 500,
) -> tuple[list[dict], list[dict], int]:
    """返回 ``(rows, notes, skipped_backtest)``。

    ``rows`` 是可以直接进训练集的完整行（来自 run 目录里的原始文件，带 system/tools），
    ``notes`` 与 ``rows`` 一一对应，写进审核项的 ``note``。
    """
    cache: dict[str, list[dict]] = {}
    rows: list[dict] = []
    notes: list[dict] = []
    skipped_backtest = 0

    for item in _eval_rows(run):
        kind = item.get("kind")
        if kind == "backtest":
            if is_mistake(item, include_param=include_param):
                skipped_backtest += 1
            continue
        if kind not in kinds:
            continue
        if not is_mistake(item, include_param=include_param):
            continue

        origin = item.get("origin") or {}
        name = origin.get("file") or EVAL_FILES.get(kind) or ""
        if name not in cache:
            cache[name] = _origin_rows(run, {"file": name})
        index = int(origin.get("row", -1))
        source_rows = cache[name]
        if not (0 <= index < len(source_rows)):
            continue
        rows.append(source_rows[index])
        gt = item.get("gt") or {}
        pred = item.get("pred") or {}
        notes.append(
            {
                "kind": kind,
                "gt": _display(gt),
                "pred": _display(pred) if pred else "(解析失败)",
            }
        )
        if len(rows) >= limit:
            break
    return rows, notes, skipped_backtest


def _display(call: dict) -> str:
    name = call.get("name") or "(空)"
    args = normalize_target_arguments(call.get("arguments") or {})
    if not args:
        return str(name)
    import json

    return f"{name} {json.dumps(args, ensure_ascii=False, sort_keys=True)}"


def requeue_mistakes(
    task: TaskSpec,
    run: RunSpec,
    *,
    kinds: tuple[str, ...] = ("holdout", "generalization"),
    include_param: bool = True,
    limit: int = 500,
) -> dict:
    """把错例写进审核队列（幂等：同句已在队列/训练集/留出集的跳过）。"""
    from ..data import conversation_key

    rows, notes, skipped_backtest = collect_mistakes(
        run, task, kinds=kinds, include_param=include_param, limit=limit
    )

    known = {conversation_key(r["conversations"]) for r in review.dataset_rows(task)}
    known |= {conversation_key(r["conversations"]) for r in split.read_holdout(task)}
    items = review.load_queue(task)
    queued = {conversation_key(i.row["conversations"]) for i in items if i.row}

    added = 0
    skipped = 0
    for row, note in zip(rows, notes):
        key = conversation_key(row["conversations"])
        if key in known or key in queued:
            skipped += 1
            continue
        item = review.ReviewItem.from_row(row, source="eval")
        item.note = f"{note['kind']}: 应为 {note['gt']} / 实际 {note['pred']}"
        items.append(item)
        queued.add(key)
        added += 1
    if added:
        review.save_queue(task, items)
    return {
        "added": added,
        "skipped_dup": skipped,
        "skipped_backtest": skipped_backtest,
        "kinds": list(kinds),
        "runId": run.run_id,
    }


def mistake_summary(run: RunSpec, task: TaskSpec, *, include_param: bool = True) -> dict:
    rows, _notes, skipped = collect_mistakes(run, task, include_param=include_param)
    return {"available": len(rows), "skippedBacktest": skipped}


def holdout_texts_for_run(run: RunSpec) -> set[str]:
    from ..data import conversation_key

    out: set[str] = set()
    for name in ("holdout.jsonl", "generalization.jsonl"):
        path: Path = run.dir() / name
        if path.exists():
            out.update(conversation_key(r["conversations"]) for r in read_jsonl(path))
    return out
