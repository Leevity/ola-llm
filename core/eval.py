"""评测：把 runner 产出的逐条预测聚合成三段指标 + 混淆矩阵 + 门禁。

三段必须分开报，混在一起会掩盖两种最常见的问题：

* ``overall``：**训练集**回测（in-sample），只看「学没学会」；
* ``holdout``：数据集内切出的留出集，看「有没有过拟合」；
* ``generalization``：全新说法，看「换个说法还认不认得」。

三项指标本身也必须分开报：

* ``intent_accuracy``：意图/标签准确率；
* ``param_exact``：**非空参数**样本的参数完全匹配率；
* ``parse_failure``：无法解析成合法 tool_call 的比例。

``gate`` 按回测算（与历史行为一致，仅表示「学没学会」）；``release_gate`` 才驱动发布：
holdout 与泛化集必须都真实存在且达标，缺一段就判失败，绝不把空集当成 0 分。
"""

from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from pathlib import Path

from .contract import active_contract, normalize_arguments
from .data import arguments_key, normalize_target_arguments, target_call, target_label
from .spec import (
    ConfusionRow,
    EvalReport,
    GateResult,
    Generalization,
    Misclassified,
    PerIntent,
    RunSpec,
    TaskSpec,
)

TOOL_CALL_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.S)
MAX_MISCLASSIFIED = 200
# 2 = 修正分层切分（每类至少 2 条 holdout）后的评测版本；与 0/1 的 run 不可直接比
SPLIT_VERSION = 2


def parse_tool_call(text: str) -> dict | None:
    """从模型输出里取第一个合法 tool_call；解析失败返回 None。"""
    if not text:
        return None
    match = TOOL_CALL_RE.search(text)
    if match:
        blob = match.group(1)
    else:
        start, end = text.find("{"), text.rfind("}")
        if start == -1 or end <= start:
            return None
        blob = text[start : end + 1]
    try:
        value = json.loads(blob)
    except json.JSONDecodeError:
        try:
            # 容忍结尾多余逗号
            value = json.loads(re.sub(r",\s*([}\]])", r"\1", blob))
        except json.JSONDecodeError:
            return None
    if not isinstance(value, dict) or not value.get("name"):
        return None
    args = value.get("arguments")
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except json.JSONDecodeError:
            args = {}
    call = {"name": str(value["name"]), "arguments": args if isinstance(args, dict) else {}}
    # 两阶段路由的第 2 阶段（默认关闭）：按完整契约丢掉非法键、归一化类型。
    # 开启后 param_exact 不再是纯模型能力，报告里会标 params.contract_normalize。
    contract = active_contract()
    if contract is not None:
        normalized, problems = normalize_arguments(call["name"], call["arguments"], contract)
        call["arguments"] = normalized
        if problems:
            call["contract_problems"] = problems
    return call


def read_raw(path: Path) -> list[dict]:
    if not path.exists():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return rows


def _pred_label(pred: dict | None, text: str, kind: str) -> str | None:
    if kind == "tool_call_router":
        return pred.get("name") if pred else None
    if pred and pred.get("name"):
        return pred["name"]
    stripped = (text or "").strip()
    return stripped[:80] if stripped else None


def _score(raw_rows: list[dict], kind: str, *, max_misclassified: int = MAX_MISCLASSIFIED) -> dict:
    """对一段预测算三项指标 + 逐意图 + 混淆矩阵 + 错例。"""
    total = 0
    correct = 0
    param_total = 0
    param_ok = 0
    parsed = 0
    per: dict[str, dict] = defaultdict(lambda: {"total": 0, "correct": 0})
    confusion: Counter[tuple[str, str]] = Counter()
    misclassified: list[Misclassified] = []

    for item in raw_rows:
        gt = item.get("gt") or {}
        gt_name = gt.get("name") or item.get("gtLabel")
        pred = item.get("pred")
        pred_name = _pred_label(pred, item.get("raw", ""), kind)
        total += 1
        parsed += 1 if pred else 0
        per[gt_name]["total"] += 1
        if pred_name == gt_name:
            correct += 1
            per[gt_name]["correct"] += 1
        else:
            confusion[(str(gt_name), str(pred_name))] += 1
        gt_args = normalize_target_arguments(gt.get("arguments") or {})
        pred_args = normalize_target_arguments((pred or {}).get("arguments") or {})
        args_ok = not gt_args or arguments_key(pred_args) == arguments_key(gt_args)
        if gt_args:
            param_total += 1
            if args_ok:
                param_ok += 1
        # 错例定义：意图错，或意图对但参数（非空时）不全对
        if (pred_name != gt_name or not args_ok) and len(misclassified) < max_misclassified:
            misclassified.append(
                Misclassified(
                    text=item.get("text", "")[:160],
                    gt=_format_gt(gt_name, gt_args),
                    pred=_format_gt(pred_name, pred_args),
                    raw=(item.get("raw") or "")[:600],
                )
            )

    overall = {
        "intent_accuracy": round(correct / total, 4) if total else 0.0,
        "param_exact": round(param_ok / param_total, 4) if param_total else 0.0,
        "parse_failure": round(1 - parsed / total, 4) if total else 1.0,
    }
    return {
        "total": total,
        "correct": correct,
        "overall": overall,
        "per": per,
        "confusion": confusion,
        "misclassified": misclassified,
    }


def _format_gt(name: str | None, args: dict) -> str:
    if not name:
        return "(解析失败)"
    if not args:
        return name
    return f"{name}{json.dumps(args, ensure_ascii=False, sort_keys=True)}"


def _generalization(scored: dict) -> Generalization:
    return Generalization(
        total=scored["total"],
        correct=scored["correct"],
        accuracy=round(scored["correct"] / scored["total"], 4) if scored["total"] else 0.0,
        samples=scored["misclassified"],
    )


def _gate(scored: dict, task: TaskSpec | None) -> GateResult:
    if task is None or scored["total"] == 0:
        return GateResult()
    checks = task.checks
    overall = scored["overall"]
    thresholds = {
        "min_intent_accuracy": checks.min_intent_accuracy,
        "min_param_exact": checks.min_param_exact,
        "max_parse_failure": checks.max_parse_failure,
    }
    failed: list[str] = []
    if overall["intent_accuracy"] < checks.min_intent_accuracy:
        failed.append("intent_accuracy")
    if overall["param_exact"] < checks.min_param_exact:
        failed.append("param_exact")
    if overall["parse_failure"] > checks.max_parse_failure:
        failed.append("parse_failure")
    return GateResult(passed=not failed, failed=failed, thresholds=thresholds)


def _release_gate(backtest: dict, holdout: dict, general: dict, task: TaskSpec | None) -> GateResult:
    """发布门禁：只看「没参与训练」的两段，且两者缺一不可。

    旧实现把 ``gate``（训练集回测）当作 done/发布的依据，93.3% 的 in-sample 分数
    因此能一路绿灯；而 holdout 只有 12 条、泛化集为 0 条时也没人拦。
    """
    if task is None:
        return GateResult()
    checks = task.checks
    thresholds = {
        "min_intent_accuracy": checks.min_intent_accuracy,
        "min_param_exact": checks.min_param_exact,
        "max_parse_failure": checks.max_parse_failure,
    }
    failed: list[str] = []
    for name, scored in (("holdout", holdout), ("generalization", general)):
        if scored["total"] == 0:
            failed.append(f"missing:{name}")
            continue
        failed.extend(f"{name}:{item}" for item in _gate(scored, task).failed)
    if backtest["overall"]["parse_failure"] > checks.max_parse_failure:
        failed.append("backtest:parse_failure")
    return GateResult(passed=not failed, failed=failed, thresholds=thresholds)


def aggregate(
    raw_rows: list[dict],
    run: RunSpec,
    task: TaskSpec | None = None,
    generalization_rows: list[dict] | None = None,
    holdout_rows: list[dict] | None = None,
) -> EvalReport:
    """``raw_rows`` 是训练集回测；另外两段由调用方显式传入（旧调用方兼容）。"""
    kind = task.kind if task else "tool_call_router"
    backtest = _score(raw_rows, kind)
    holdout = _score(holdout_rows or [], kind)
    general = _score(generalization_rows or [], kind)

    segments = ["backtest"]
    if holdout["total"]:
        segments.append("holdout")
    if general["total"]:
        segments.append("generalization")

    return EvalReport(
        run_id=run.run_id,
        split_version=SPLIT_VERSION,
        mode="+".join(segments),
        evaluated_segments=segments,
        overall=backtest["overall"],
        per_intent=[
            PerIntent(
                intent=k,
                total=v["total"],
                correct=v["correct"],
                accuracy=round(v["correct"] / v["total"], 4) if v["total"] else 0.0,
            )
            for k, v in sorted(backtest["per"].items(), key=lambda kv: (-kv[1]["total"], str(kv[0])))
        ],
        confusion=[
            ConfusionRow(gt=g_, pred=p_, count=c) for (g_, p_), c in backtest["confusion"].most_common(30)
        ],
        misclassified=backtest["misclassified"],
        holdout=_generalization(holdout),
        generalization=_generalization(general),
        splits={
            "train": backtest["total"],
            "holdout": holdout["total"],
            "generalization": general["total"],
        },
        gate=_gate(backtest, task),
        holdout_gate=_gate(holdout, task),
        release_gate=_release_gate(backtest, holdout, general, task),
        params=run.eval,
    )


def load_dataset_meta(path: Path) -> list[dict]:
    from .data import read_jsonl

    return read_jsonl(path) if path.exists() else []
