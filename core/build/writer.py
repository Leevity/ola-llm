"""数据集落盘：去重、排序、写出 ``dataset.jsonl`` 与 ``build.json``。"""

from __future__ import annotations

import json
from collections import OrderedDict
from pathlib import Path

from ..data import conversation_key, label_key, read_jsonl, target_call, to_disk_row, write_jsonl
from ..spec import TaskSpec, sha256_file

DEDUPE_REPORT_LIMIT = 20


def merge_rows(rows: list[dict]) -> tuple[list[dict], int]:
    """按 (对话, 标注) 去重；同句异标保留参数更完整的一条。"""
    by_key: "OrderedDict[tuple[str, str], dict]" = OrderedDict()
    dropped = 0
    for row in rows:
        key = (conversation_key(row["conversations"]), label_key(row["conversations"]))
        if key in by_key:
            dropped += 1
            continue
        by_key[key] = row

    # 同句多标：保留参数最全的那条，其余删掉，保证 conflict.duplicate 为 pass
    by_text: dict[str, list[dict]] = {}
    for (text, _), row in by_key.items():
        by_text.setdefault(text, []).append(row)
    result: list[dict] = []
    for text, group in by_text.items():
        if len(group) == 1:
            result.append(group[0])
            continue
        group.sort(key=lambda r: -len((target_call(r["conversations"]) or {}).get("arguments") or {}))
        result.append(group[0])
        dropped += len(group) - 1
    return result, dropped


def write_dataset(task: TaskSpec, rows: list[dict]) -> Path:
    path = task.dir() / "dataset.jsonl"
    # 训练文件里的 tools / tool_calls 必须是 JSON 字符串：上游 SFTDataset 的 Features 这么声明
    write_jsonl(path, (to_disk_row(row["conversations"]) for row in rows))
    return path


def write_build_report(task: TaskSpec, stats: dict, source: str, extra: dict | None = None) -> Path:
    from ..spec import now_iso

    path = task.dir() / "build.json"
    payload = {"generated_at": now_iso(), "source": source, **stats, **(extra or {})}
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def dataset_summary(task: TaskSpec) -> dict:
    path = task.dir() / "dataset.jsonl"
    if not path.exists():
        return {"exists": False, "rows": 0}
    rows = read_jsonl(path)
    return {
        "exists": True,
        "rows": len(rows),
        "sha256": sha256_file(path),
        "per_intent": _counts(rows),
    }


def _counts(rows: list[dict]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for row in rows:
        call = target_call(row["conversations"])
        label = (call or {}).get("name") or "(content)"
        counts[label] = counts.get(label, 0) + 1
    return dict(sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])))
