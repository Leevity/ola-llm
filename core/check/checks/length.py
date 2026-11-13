"""长度门禁。

* ``length.target``（block）：目标被截成空 —— 这条样本学不到任何东西，训练必坏；
* ``length.budget``（block/warn）：总长度超过上限（block），或已用掉 >90% 预算（warn）。
  ``required_len = ceil(tokens_max * 1.1)`` 只是推荐值，写进报告供一键应用。
"""

from __future__ import annotations

from ..context import MAX_SAMPLES, CheckContext
from ...spec import CheckResult
from ...tokens import suggested_max_seq_len


def check_length(ctx: CheckContext) -> list[CheckResult]:
    results: list[CheckResult] = []
    empty: list[dict] = []
    truncated: list[dict] = []
    for idx, measure in enumerate(ctx.measures):
        text = ctx.text_at(idx)
        if measure.target_tokens == 0:
            empty.append({"text": text, "tokens": measure.tokens})
        elif measure.truncated:
            truncated.append(
                {"text": text, "tokens": measure.tokens, "target_tokens": measure.target_tokens}
            )

    tokens_max = max((m.tokens for m in ctx.measures), default=0)
    ratio = ctx.task.checks.max_length_ratio
    suggested = suggested_max_seq_len(tokens_max, ratio)

    if empty:
        results.append(
            CheckResult(
                id="length.target",
                level="block",
                message=f"{len(empty)}/{len(ctx.rows)} 样本 assistant 目标被截断为空（max_seq_len={ctx.max_seq_len}）",
                count=len(empty),
                detail={
                    "max_seq_len": ctx.max_seq_len,
                    "tokens_max": tokens_max,
                    "suggested_max_seq_len": suggested,
                },
                samples=empty[:MAX_SAMPLES],
                fix=f"把 max_seq_len 设为 {suggested} 或更大（体检页可一键应用）",
            )
        )
    elif truncated:
        results.append(
            CheckResult(
                id="length.target",
                level="warn",
                message=f"{len(truncated)}/{len(ctx.rows)} 样本被截断（目标仍完整保留）",
                count=len(truncated),
                samples=truncated[:MAX_SAMPLES],
                detail={"max_seq_len": ctx.max_seq_len, "tokens_max": tokens_max},
                fix=f"截断会丢掉 prompt 尾部信息，建议 max_seq_len ≥ {suggested}",
            )
        )
    else:
        results.append(
            CheckResult(
                id="length.target",
                level="pass",
                message=f"全部 {len(ctx.rows)} 样本目标完整（max_seq_len={ctx.max_seq_len}）",
            )
        )

    if tokens_max > ctx.max_seq_len:
        results.append(
            CheckResult(
                id="length.budget",
                level="block",
                message=f"最长样本 {tokens_max} tokens 超过 max_seq_len={ctx.max_seq_len}",
                detail={"tokens_max": tokens_max, "max_seq_len": ctx.max_seq_len, "suggested": suggested},
                fix=f"把 max_seq_len 提到 {suggested}，或压缩工具表/系统提示词",
            )
        )
    elif tokens_max > ctx.max_seq_len * ratio:
        results.append(
            CheckResult(
                id="length.budget",
                level="warn",
                message=(
                    f"最长样本 {tokens_max} tokens 已用掉 "
                    f"{tokens_max / ctx.max_seq_len:.0%} 的长度预算（阈值 {ratio:.0%}）"
                ),
                detail={
                    "tokens_max": tokens_max,
                    "max_seq_len": ctx.max_seq_len,
                    "ratio": round(tokens_max / ctx.max_seq_len, 4),
                    "suggested": suggested,
                },
                fix=f"建议 max_seq_len ≥ {suggested}，给新增样本留余量",
            )
        )
    else:
        results.append(
            CheckResult(
                id="length.budget",
                level="pass",
                message=f"最长样本 {tokens_max} tokens，占预算 {tokens_max / max(ctx.max_seq_len, 1):.0%}",
                detail={"tokens_max": tokens_max, "max_seq_len": ctx.max_seq_len},
            )
        )
    return results
