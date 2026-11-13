"""覆盖度与平衡（warn）。

* ``coverage.intent``：每个意图的样本数是否达标（工具表里的每个工具都要有样本）；
* ``coverage.params``：**需要抽参**的意图里，有多少条样本带齐了参数。
  这是「意图对、参数全空」的根因指标，和评测里的 ``param_exact`` 一一对应；
* ``coverage.param_names``：每个参数名有多少条样本。参数名只出现 1~2 次时，
  64M 模型不可能学会稳定抽取（原 371 条里 50 个参数名多数如此）；
* ``balance.ratio`` / ``unknown.ratio``：长尾与误触发风险；
* ``eval.splits``：三段评测的留出/泛化数据是否真的存在、覆盖多少意图。
  ``generalization_shortfall`` 与 ``generalization_source`` 此前写进 build.json
  却没有任何消费者，泛化集「只是加了个语气词」的问题一直不会被摆到台面上。
"""

from __future__ import annotations

from collections import Counter, defaultdict

from ..context import CheckContext
from ...data import normalize_target_arguments, read_jsonl, target_call, target_label
from ...spec import CheckResult

MAX_LIST = 30
# 与 tools/augment_router_data.py 的 MIN_PER_KEY 对齐（留 2 条余量）
MIN_SAMPLES_PER_PARAM = 10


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


def check_param_name_coverage(ctx: CheckContext) -> list[CheckResult]:
    """每个参数名至少要有足够样本，否则 param_exact 低是数据问题而非超参问题。"""
    counts: Counter = Counter()
    for call in ctx.calls():
        for key in normalize_target_arguments((call or {}).get("arguments") or {}):
            counts[key] += 1
    if not counts:
        return [
            CheckResult(
                id="coverage.param_names",
                level="warn",
                message="数据集中没有任何带参样本，模型无法学习参数抽取",
                fix="运行 python tools/augment_router_data.py 生成带参样本后重新导入",
            )
        ]
    minimum = min(counts.values())
    thin = sorted(((k, v) for k, v in counts.items() if v < MIN_SAMPLES_PER_PARAM), key=lambda kv: kv[1])
    if thin:
        return [
            CheckResult(
                id="coverage.param_names",
                level="warn",
                message=f"{len(thin)}/{len(counts)} 个参数名样本不足 {MIN_SAMPLES_PER_PARAM} 条（最少 {minimum} 条）",
                count=len(thin),
                detail={"thin": [{"name": k, "samples": v} for k, v in thin[:MAX_LIST]], "min": minimum},
                fix="运行 python tools/augment_router_data.py 扩充后重新 build；调超参无法弥补",
            )
        ]
    return [
        CheckResult(
            id="coverage.param_names",
            level="pass",
            message=f"{len(counts)} 个参数名，每个至少 {MIN_SAMPLES_PER_PARAM} 条样本",
        )
    ]


def check_eval_splits(ctx: CheckContext) -> list[CheckResult]:
    """三段评测的数据是否撑得起发布门禁（只告警，不阻断训练）。"""
    import json

    task = ctx.task
    holdout = read_jsonl(task.dir() / "holdout.jsonl") if (task.dir() / "holdout.jsonl").exists() else []
    general = (
        read_jsonl(task.dir() / "generalization.jsonl")
        if (task.dir() / "generalization.jsonl").exists()
        else []
    )
    build_path = task.dir() / "build.json"
    build = json.loads(build_path.read_text(encoding="utf-8")) if build_path.exists() else {}
    train_labels = {str(x) for x in ctx.labels() if x}
    holdout_labels = {str(target_label(r["conversations"])) for r in holdout}
    covered = train_labels & holdout_labels
    results: list[CheckResult] = []

    if not holdout:
        results.append(
            CheckResult(
                id="eval.splits",
                level="warn",
                message="没有 holdout，发布门禁必然不通过",
                fix="重新 build 数据集，让分层切分产出留出集",
            )
        )
    elif train_labels and len(covered) / len(train_labels) < 0.8:
        results.append(
            CheckResult(
                id="eval.splits",
                level="warn",
                message=f"holdout 只覆盖 {len(covered)}/{len(train_labels)} 个意图",
                detail={"covered": len(covered), "total": len(train_labels), "holdout_rows": len(holdout)},
                fix="提高 holdout_ratio 或给长尾意图补样本",
            )
        )

    if not general:
        results.append(
            CheckResult(
                id="eval.generalization",
                level="warn",
                message="没有泛化集，发布门禁必然不通过",
                fix="配置 generation.generalization_per_intent 并重新 build",
            )
        )
    else:
        shortfall = int(build.get("generalization_shortfall") or 0)
        source = build.get("generalization_source") or "template"
        if shortfall:
            results.append(
                CheckResult(
                    id="eval.generalization",
                    level="warn",
                    message=f"泛化集仍有 {shortfall} 条缺额（source={source}）",
                    detail={"shortfall": shortfall, "rows": len(general)},
                    fix="补足每个意图的泛化样本，缺额意图的分数不代表该意图",
                )
            )
        if source == "template":
            results.append(
                CheckResult(
                    id="eval.generalization",
                    level="warn",
                    message="泛化集来自模板前后缀变体，不能证明「换个说法还认得」",
                    detail={"rows": len(general), "source": source},
                    fix="用 LLM 合成或人工编写语义级改写句，再重新评测",
                )
            )
    return results
