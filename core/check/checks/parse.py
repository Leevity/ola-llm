"""目标输出可解析（block）：保证训练目标与评测解析器使用同一套契约。"""

from __future__ import annotations

from ..context import MAX_SAMPLES, CheckContext
from ...data import target_call, target_label, user_text
from ...spec import CheckResult


def check_parse(ctx: CheckContext) -> list[CheckResult]:
    tools = set(ctx.task.tool_names())
    bad: list[dict] = []
    unknown_tool: list[dict] = []

    for row in ctx.rows:
        text = user_text(row["conversations"])[:80]
        if ctx.task.kind == "tool_call_router":
            call = target_call(row["conversations"])
            if not call or not call.get("name"):
                bad.append({"text": text, "reason": "缺少 tool_calls"})
                continue
            if not isinstance(call.get("arguments"), dict):
                bad.append({"text": text, "reason": "arguments 不是对象"})
            elif call["name"] not in tools:
                unknown_tool.append({"text": text, "name": call["name"]})
        elif not target_label(row["conversations"]):
            bad.append({"text": text, "reason": "assistant 目标为空"})

    results: list[CheckResult] = []
    if bad:
        results.append(
            CheckResult(
                id="parse.target",
                level="block",
                message=f"{len(bad)} 条样本的目标无法解析",
                count=len(bad),
                samples=bad[:MAX_SAMPLES],
                fix="修正标注或从数据集剔除",
            )
        )
    else:
        results.append(CheckResult(id="parse.target", level="pass", message="全部目标均可解析"))

    if unknown_tool:
        results.append(
            CheckResult(
                id="parse.tool",
                level="block",
                message=f"{len(unknown_tool)} 条目标引用了工具表之外的工具",
                count=len(unknown_tool),
                samples=unknown_tool[:MAX_SAMPLES],
                fix="工具表是契约，目标必须取自 tools.json",
            )
        )
    return results
