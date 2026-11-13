"""两个 run 的对比：指标、逐意图、混淆、拆分大小、训练条件差异。

用途是回答「这次比上次好吗、好在哪、是不是因为换了条件」。所以除了数字，
必须把**训练条件是否一致**摆出来 —— 数据集 sha 变了、底座换了、超参动了，
指标差异就不该被当成模型改进。
"""

from __future__ import annotations

from .spec import EvalReport, RunSpec, TaskSpec

METRICS = ("intent_accuracy", "param_exact", "parse_failure")
TOP_CONFUSION = 10


def _eval(run: RunSpec) -> EvalReport:
    from .runs import read_eval

    report = read_eval(run.run_id)
    return report or EvalReport(run_id=run.run_id)


def _delta(a: float | None, b: float | None) -> float | None:
    """``Δ(B-A)``：正数表示 B 比 A 好，与表格表头一致。"""
    if a is None or b is None:
        return None
    return round(b - a, 4)


def _per_intent(report: EvalReport) -> dict[str, dict]:
    return {
        row.intent: {"total": row.total, "correct": row.correct, "accuracy": row.accuracy}
        for row in report.per_intent
    }


def _confusion(report: EvalReport) -> dict[str, int]:
    return {f"{row.gt} → {row.pred}": row.count for row in report.confusion}


def env_diff(a: RunSpec, b: RunSpec, task: TaskSpec | None = None) -> list[dict]:
    """列出影响可比性的差异；空列表 = 两次训练条件一致。"""
    diffs: list[dict] = []

    def add(field: str, mine, theirs) -> None:
        if mine != theirs:
            diffs.append({"field": field, "a": mine, "b": theirs})

    add("dataset.sha256", a.dataset.sha256[:16], b.dataset.sha256[:16])
    add("dataset.rows", a.dataset.rows, b.dataset.rows)
    add("base.name", a.base.name, b.base.name)
    add("base.sha256", (a.base.sha256 or "")[:16], (b.base.sha256 or "")[:16])
    add("engine", a.engine.name, b.engine.name)
    for key in (
        "epochs",
        "batch_size",
        "learning_rate",
        "max_seq_len",
        "lora_rank",
        "dtype",
        "seed",
        "pad_strategy",
        "accumulation_steps",
    ):
        add(f"hyperparams.{key}", getattr(a.hyperparams, key), getattr(b.hyperparams, key))
    if task is not None:
        from .tasks import contract_hash, get as get_task

        # 以前两侧都算 ``contract_hash(task)``，恒等，跨任务的契约差异永远发现不了。
        hash_a = contract_hash(task)[:16]
        hash_b = hash_a
        if b.task_id != a.task_id:
            try:
                hash_b = contract_hash(get_task(b.task_id))[:16]
            except (FileNotFoundError, ValueError):
                hash_b = None
        add("task.contract", hash_a, hash_b)
    return diffs


def compare(a: RunSpec, b: RunSpec, task: TaskSpec | None = None) -> dict:
    """返回 ``{a, b, metrics, perIntent, confusion, splits, envDiff, comparable}``。"""
    report_a, report_b = _eval(a), _eval(b)

    metrics = {}
    for key in METRICS:
        left = report_a.overall.get(key)
        right = report_b.overall.get(key)
        metrics[key] = {"a": left, "b": right, "delta": _delta(left, right)}
    # 只比 in-sample 会鼓励过拟合：把留出集与泛化集准确率也摆到主表里
    for label, attr in (("holdout", "holdout"), ("generalization", "generalization")):
        seg_a, seg_b = getattr(report_a, attr), getattr(report_b, attr)
        left = seg_a.accuracy if seg_a.total else None
        right = seg_b.accuracy if seg_b.total else None
        metrics[f"{label}.intent_accuracy"] = {"a": left, "b": right, "delta": _delta(left, right)}

    per_a, per_b = _per_intent(report_a), _per_intent(report_b)
    rows = []
    for intent in sorted(set(per_a) | set(per_b)):
        left, right = per_a.get(intent), per_b.get(intent)
        rows.append(
            {
                "intent": intent,
                "a": left,
                "b": right,
                "delta": _delta(
                    left["accuracy"] if left else None,
                    right["accuracy"] if right else None,
                ),
            }
        )

    conf_a, conf_b = _confusion(report_a), _confusion(report_b)
    confusion = [
        {
            "pair": pair,
            "a": conf_a.get(pair, 0),
            "b": conf_b.get(pair, 0),
            "delta": conf_b.get(pair, 0) - conf_a.get(pair, 0),
        }
        for pair in sorted(set(conf_a) | set(conf_b), key=lambda p: -(conf_a.get(p, 0) + conf_b.get(p, 0)))
    ][: TOP_CONFUSION * 2]

    splits = {
        "a": report_a.splits,
        "b": report_b.splits,
        "holdout": {"a": report_a.holdout.model_dump(), "b": report_b.holdout.model_dump()},
        "generalization": {
            "a": report_a.generalization.model_dump(),
            "b": report_b.generalization.model_dump(),
        },
    }
    diffs = env_diff(a, b, task)
    if report_a.split_version != report_b.split_version:
        # 切分算法变过（例如 v1 的 12 条 holdout → v2 的每类 ≥2 条），指标不可直接比
        diffs.append(
            {
                "field": "eval.split_version",
                "a": report_a.split_version,
                "b": report_b.split_version,
            }
        )
    def _release(r: EvalReport) -> dict:
        return r.release_gate.model_dump()

    return {
        "a": {
            "runId": a.run_id,
            "status": a.status,
            "createdAt": a.created_at,
            "splitVersion": report_a.split_version,
            "gate": report_a.gate.model_dump(),
            "holdoutGate": report_a.holdout_gate.model_dump(),
            "releaseGate": _release(report_a),
        },
        "b": {
            "runId": b.run_id,
            "status": b.status,
            "createdAt": b.created_at,
            "splitVersion": report_b.split_version,
            "gate": report_b.gate.model_dump(),
            "holdoutGate": report_b.holdout_gate.model_dump(),
            "releaseGate": _release(report_b),
        },
        "metrics": metrics,
        "perIntent": rows,
        "confusion": confusion,
        "splits": splits,
        "envDiff": diffs,
        "comparable": not diffs,
    }


def format_text(result: dict) -> str:
    """CLI 用的纯文本表格。"""
    a_id = result["a"]["runId"]
    b_id = result["b"]["runId"]
    lines = [f"A = {a_id}", f"B = {b_id}", ""]
    lines.append(f"{'metric':<18}{'A':>10}{'B':>10}{'Δ(B-A)':>10}")
    for key, row in result["metrics"].items():
        delta = row["delta"]
        lines.append(f"{key:<18}{_fmt(row['a']):>10}{_fmt(row['b']):>10}{_fmt(delta):>10}")
    lines.append("")
    lines.append(f"{'intent':<28}{'A':>10}{'B':>10}{'Δ':>10}")
    for row in result["perIntent"]:
        lines.append(
            f"{row['intent']:<28}{_fmt((row['a'] or {}).get('accuracy')):>10}"
            f"{_fmt((row['b'] or {}).get('accuracy')):>10}{_fmt(row['delta']):>10}"
        )
    lines.append("")
    holdout = result["splits"]["holdout"]
    general = result["splits"]["generalization"]
    lines.append(
        f"holdout  A {_fmt(holdout['a'].get('accuracy'))} ({holdout['a'].get('total')} 条)   "
        f"B {_fmt(holdout['b'].get('accuracy'))} ({holdout['b'].get('total')} 条)"
    )
    lines.append(
        f"泛化集    A {_fmt(general['a'].get('accuracy'))} ({general['a'].get('total')} 条)   "
        f"B {_fmt(general['b'].get('accuracy'))} ({general['b'].get('total')} 条)"
    )
    if result["envDiff"]:
        lines.append("")
        lines.append("训练条件不一致（指标不能直接比）：")
        for diff in result["envDiff"]:
            lines.append(f"  {diff['field']}: {diff['a']} → {diff['b']}")
    return "\n".join(lines)


def _fmt(value) -> str:
    if value is None:
        return "-"
    if isinstance(value, float):
        return f"{value:.3f}"
    return str(value)
