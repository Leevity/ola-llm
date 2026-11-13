"""检查项注册与执行，产出 ``health.json``。"""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Callable

from ..data import conversation_key, normalize_target_arguments, target_call, target_label
from ..spec import CheckResult, HealthReport, TaskSpec, sha256_file
from ..tokens import TokenizerAdapter, suggested_max_seq_len
from .checks.conflict import check_conflict
from .checks.coverage import check_coverage, check_eval_splits, check_param_name_coverage
from .checks.length import check_length
from .checks.parse import check_parse
from .checks.schema import check_schema
from .checks.tokenizer import check_tokenizer
from .context import CheckContext

CheckFn = Callable[[CheckContext], list[CheckResult]]

CHECKS: list[CheckFn] = [
    check_length,
    check_conflict,
    check_parse,
    check_coverage,
    check_schema,
    check_tokenizer,
    check_eval_splits,
    check_param_name_coverage,
]


def run_checks(
    task: TaskSpec,
    rows: list[dict],
    tokenizer: TokenizerAdapter,
    max_seq_len: int,
    dataset_path: Path | None = None,
    dataset_sha256: str | None = None,
    base_tokenizer_dir: Path | str | None = None,
) -> HealthReport:
    if not rows:
        raise ValueError("数据集为空：至少需要 2 条样本")
    if len({target_label(r["conversations"]) for r in rows}) < 2:
        raise ValueError("数据集只有 1 个类别：无法训练分类/路由任务")

    measures = [tokenizer.measure(r["conversations"], max_seq_len) for r in rows]
    sha = dataset_sha256 or (sha256_file(dataset_path) if dataset_path else "")
    ctx = CheckContext(
        task=task,
        rows=rows,
        tokenizer=tokenizer,
        max_seq_len=max_seq_len,
        dataset_path=dataset_path,
        dataset_sha256=sha,
        measures=measures,
        base_tokenizer_dir=Path(base_tokenizer_dir) if base_tokenizer_dir else None,
    )
    results: list[CheckResult] = []
    for fn in CHECKS:
        results.extend(fn(ctx))

    tokens_max = max(m.tokens for m in measures)
    ratio = task.checks.max_length_ratio
    report = HealthReport(
        dataset_sha256=sha,
        dataset_rows=len(rows),
        max_seq_len=max_seq_len,
        tokens_max=tokens_max,
        required_len=int(tokens_max * 1.1 + 0.999),
        suggested_max_seq_len=suggested_max_seq_len(tokens_max, ratio),
        checks=results,
    )
    return report.recompute_verdict()


def build_stats(task: TaskSpec, rows: list[dict], tokenizer: TokenizerAdapter) -> dict:
    from .context import row_tools

    counts = Counter(target_label(r["conversations"]) for r in rows)
    calls = [target_call(r["conversations"]) for r in rows]
    with_args = sum(1 for c in calls if c and normalize_target_arguments(c.get("arguments")))
    nonempty = sum(1 for c in calls if c and c.get("name") and c["name"] != "unknown")
    lengths = [len(tokenizer.encode(tokenizer.render(r["conversations"], tools=row_tools(r)))) for r in rows]
    return {
        "rows": len(rows),
        "per_intent": dict(sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))),
        "intents": len(counts),
        "param_coverage": round(with_args / nonempty, 4) if nonempty else 0.0,
        "with_args": with_args,
        "tokens_min": min(lengths) if lengths else 0,
        "tokens_max": max(lengths) if lengths else 0,
        "duplicate_texts": sum(
            1 for c in Counter(conversation_key(r["conversations"]) for r in rows).values() if c > 1
        ),
    }
