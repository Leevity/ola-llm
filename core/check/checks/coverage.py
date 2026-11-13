"""覆盖度与平衡（warn）。

* ``coverage.intent``：每个意图的样本数是否达标（工具表里的每个工具都要有样本）；
* ``coverage.params``：**需要抽参**的意图里，有多少条样本带齐了参数。
  这是「意图对、参数全空」的根因指标，和评测里的 ``param_exact`` 一一对应；
* ``balance.ratio`` / ``unknown.ratio``：长尾与误触发风险。
"""

from __future__ import annotations

from collections import Counter, defaultdict

from ..context import CheckContext
from ...data import normalize_target_arguments, target_call
from ...spec import CheckResult

MAX_LIST = 30


def _required_params(ctx: CheckContext) -> dict[str, set[str]]:
    """每个意图「应该抽到」的参数键：优先取 catalog 的 ``params:``，否则用数据里出现过的键。"""
    from ...build.template import parse_catalog

    required: dict[str, set[str]] = {}
    catalog_text = ctx.task.catalog_text() if ctx.task.exists_tools() else None
    if catalog_text:
        for intent in parse_catalog(catalog_text):
            if intent.params:
                required[intent.name] = set(intent.params)

    observed: dict[str, set[str]] = defaultdict(set)
    for call in ctx.calls():
        if not call or not call.get("name"):
            continue
        observed[call["name"]].update(normalize_target_arguments(call.get("arguments")))
    for name, keys in observed.items():
        required.setdefault(name, keys)
    required.pop("unknown", None)
    return required


def check_coverage(ctx: CheckContext) -> list[CheckResult]:
    tools = ctx.task.tool_names()
    counts = Counter(ctx.labels())
    min_per = ctx.task.checks.min_per_intent_samples
    results: list[CheckResult] = []

    missing = [t for t in tools if counts.get(t, 0) == 0]
    thin = {t: counts.get(t, 0) for t in tools if 0 < counts.get(t, 0) < min_per}
    if not missing and not thin:
        results.append(
            CheckResult(id="coverage.intent", level="pass", message=f"每个意图至少 {min_per} 条样本")
        )
    else:
        if missing:
            results.append(
                CheckResult(
                    id="coverage.intent",
                    level="warn",
                    message=f"{len(missing)} 个工具没有任何训练样本",
                    count=len(missing),
                    detail={"missing": missing[:MAX_LIST], "min_per_intent_samples": min_per},
                    fix="模板展开会为每个意图生成变体，或从 LLM 合成补充",
                )
            )
        if thin:
            sorted_thin = dict(sorted(thin.items(), key=lambda kv: kv[1]))
            results.append(
                CheckResult(
                    id="coverage.intent",
                    level="warn",
                    message=f"{len(thin)} 个意图样本数低于 {min_per}",
                    count=len(thin),
                    detail={
                        "thin": dict(list(sorted_thin.items())[:MAX_LIST]),
                        "min_per_intent_samples": min_per,
                    },
                    fix="对样本最少的意图追加变体/参数样例",
                )
            )

    required = _required_params(ctx)
    total_needed = 0
    complete = 0
    by_intent: dict[str, dict] = {}
    for call in ctx.calls():
        if not call or not call.get("name"):
            continue
        need = required.get(call["name"])
        if not need:
            continue
        total_needed += 1
        keys = set(normalize_target_arguments(call.get("arguments")))
        item = by_intent.setdefault(call["name"], {"needed": 0, "complete": 0})
        item["needed"] += 1
        if need <= keys:
            complete += 1
            item["complete"] += 1
    ratio = complete / total_needed if total_needed else 1.0
    worst = sorted(
        (
            {"intent": k, "complete": v["complete"], "needed": v["needed"],
             "ratio": round(v["complete"] / v["needed"], 3)}
            for k, v in by_intent.items()
        ),
        key=lambda i: (i["ratio"], -i["needed"]),
    )
    results.append(
        CheckResult(
            id="coverage.params",
            level="warn" if ratio < 0.5 else "pass",
            message=(
                f"{complete}/{total_needed} 条需要抽参的样本带齐参数"
                f"（覆盖率 {ratio:.1%}）"
            ),
            count=complete,
            detail={
                "complete": complete,
                "needed": total_needed,
                "ratio": round(ratio, 4),
                "worst": worst[:MAX_LIST],
            },
            fix="用模板 param_samples 或 LLM 合成补充带参数的样本，审核后并入数据集",
        )
    )

    if counts:
        top, low = max(counts.values()), min(counts.values())
        if low and top / low > 5:
            results.append(
                CheckResult(
                    id="balance.ratio",
                    level="warn",
                    message=f"最大类/最小类 = {top}/{low} = {top / low:.1f} > 5",
                    detail={"max": top, "min": low},
                    fix="给长尾意图补样本",
                )
            )

    total = sum(counts.values())
    unknown = counts.get("unknown", 0)
    unknown_ratio = unknown / total if total else 0.0
    if total and unknown_ratio < 0.03:
        results.append(
            CheckResult(
                id="unknown.ratio",
                level="warn",
                message=f"unknown 占比 {unknown_ratio:.1%} < 3%，容易对无关请求误触发工具",
                detail={"unknown": unknown, "total": total, "ratio": round(unknown_ratio, 4)},
                fix="补充 unknown 兜底样本",
            )
        )
    return results
