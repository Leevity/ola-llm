"""同句异标（block）：同一 system+user 文本对应多个不同标注。"""

from __future__ import annotations

from collections import defaultdict

from ..context import MAX_SAMPLES, CheckContext
from ...data import conversation_key, label_key
from ...spec import CheckResult


def check_conflict(ctx: CheckContext) -> list[CheckResult]:
    buckets: dict[str, dict[str, list[int]]] = defaultdict(lambda: defaultdict(list))
    for idx, row in enumerate(ctx.rows):
        key = conversation_key(row["conversations"])
        buckets[key][label_key(row["conversations"])].append(idx)

    conflicts = [(key, labels) for key, labels in buckets.items() if len(labels) > 1]
    if not conflicts:
        return [CheckResult(id="conflict.duplicate", level="pass", message="未发现同句异标")]

    samples = []
    involved = 0
    for key, labels in conflicts[:MAX_SAMPLES]:
        involved += sum(len(v) for v in labels.values())
        samples.append(
            {
                "text": key.splitlines()[-1][:120] if key else "",
                "labels": sorted(labels.keys()),
                "indices": {lab: idxs[:3] for lab, idxs in labels.items()},
            }
        )
    return [
        CheckResult(
            id="conflict.duplicate",
            level="block",
            message=f"同句存在 ≥2 个不同标注：{len(conflicts)} 组",
            count=len(conflicts),
            detail={"conflicts": len(conflicts), "involved_rows": involved},
            samples=samples,
            fix="只保留参数更完整的那条标注（模板构建会自动去重）",
        )
    ]
