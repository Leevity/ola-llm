"""工具契约体检：schema 缺失 / 类型冲突 / catalog 未声明的键。

注意 64M 模型的上下文预算：``templates/tool-call-router/tools.json`` 是**精简契约**
（只有 name + 短 description）。实测把完整 51 工具 JSON Schema 拼进 prompt 会让
tools 表从 2295 tokens 涨到 5293 tokens，直接击穿 ``max_seq_len=2900``。完整契约
因此单独存档在 ``docs/tool-contract-full.json``，参数抽取能力靠带参样本教
（见 ``coverage.param_names``）。

只有在「既没有精简契约的说明、也没有完整契约存档」时，缺 parameters 才是错误。
"""

from __future__ import annotations

from ..context import CheckContext, row_tools
from ...build.template import parse_catalog
from ...data import normalize_target_arguments
from ...schema import catalog_mismatches, derive_schema, summary
from ...spec import CheckResult

MAX_LIST = 20


def check_schema(ctx: CheckContext) -> list[CheckResult]:
    tools = row_tools(ctx.rows[0]) if ctx.rows else None
    if not tools:
        tools = ctx.task.tools() if ctx.task.exists_tools() else []
    if not tools:
        return []

    derived = derive_schema(tools, ctx.rows)
    stats = summary(derived)
    results: list[CheckResult] = []

    observed = [name for name, entry in derived.items() if entry["properties"]]
    missing = [name for name in observed if not derived[name]["hasParameters"]]
    if missing:
        from ... import paths

        archived = (paths.REPO_ROOT / "docs" / "tool-contract-full.json").exists()
        has_param_rows = any(
            normalize_target_arguments((call or {}).get("arguments"))
            for call in ctx.calls()
        )
        if archived:
            # 精简契约是预算约束下的设计选择，不是疏漏；别再误导用户去贴回 schema
            results.append(
                CheckResult(
                    id="schema.parameters",
                    level="pass",
                    message=f"精简契约（{len(missing)} 个工具未内联 parameters）+ 完整 schema 已存档",
                    detail={
                        "compactTools": len(missing),
                        "fullContract": str(paths.REPO_ROOT / "docs" / "tool-contract-full.json"),
                        "note": "参数抽取能力由带参样本覆盖度决定，见 coverage.param_names",
                    },
                )
            )
        else:
            # 真正缺契约：有带参样本却没有任何地方定义参数 → 阻断训练
            results.append(
                CheckResult(
                    id="schema.parameters",
                    level="block" if has_param_rows else "warn",
                    message=f"{len(missing)}/{len(observed)} 个有参数的工具没有 parameters 声明，且未找到完整契约存档",
                    count=len(missing),
                    detail={
                        "missing": missing[:MAX_LIST],
                        "hasParameters": stats["hasParameters"],
                        "withObservedParams": stats["withObservedParams"],
                    },
                    fix="把推导出的 JSON Schema 存到 docs/tool-contract-full.json，或在 tools.json 内联 parameters（会改变 tools_sha256，需重训）",
                )
            )
    elif observed:
        results.append(
            CheckResult(
                id="schema.parameters",
                level="pass",
                message=f"{len(observed)} 个有参数的工具都已声明 parameters",
            )
        )

    conflicts = [
        {"tool": name, **conflict}
        for name, entry in derived.items()
        for conflict in entry["conflicts"]
    ]
    if conflicts:
        results.append(
            CheckResult(
                id="schema.type",
                level="warn",
                message=f"{len(conflicts)} 个参数键在数据里出现多种类型",
                count=len(conflicts),
                detail={"conflicts": conflicts[:MAX_LIST]},
                fix="统一数据里的参数类型（例如 path 一律用字符串），否则模型无法稳定生成",
            )
        )

    catalog_text = ctx.task.catalog_text()
    if catalog_text:
        declared = {i.name: set(i.params) for i in parse_catalog(catalog_text) if i.params}
        mismatches = catalog_mismatches(derived, declared)
        if mismatches:
            results.append(
                CheckResult(
                    id="schema.catalog",
                    level="warn",
                    message=f"{len(mismatches)} 个工具的 catalog params 与数据不一致",
                    count=len(mismatches),
                    detail={"mismatches": mismatches[:MAX_LIST]},
                    fix="让 catalog.md 的 params: 与实际参数键一致；覆盖率检查也读它",
                )
            )
    return results
