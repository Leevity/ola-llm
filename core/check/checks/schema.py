"""工具契约体检（warn）：schema 缺失 / 类型冲突 / catalog 未声明的键。

只告警不阻断：``tools.json`` 缺 ``parameters`` 不会让训练失败，但会让模型学不会
参数该长什么样，属于典型的「意图对、参数全错」。这里把问题摆出来，由人决定是否
把推导出的 schema 贴回去（本工具不会自动写回，``tools_sha256`` 必须保持稳定）。
"""

from __future__ import annotations

from ..context import CheckContext, row_tools
from ...build.template import parse_catalog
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
        results.append(
            CheckResult(
                id="schema.parameters",
                level="warn",
                message=f"{len(missing)}/{len(observed)} 个有参数的工具没有 parameters 声明",
                count=len(missing),
                detail={
                    "missing": missing[:MAX_LIST],
                    "hasParameters": stats["hasParameters"],
                    "withObservedParams": stats["withObservedParams"],
                },
                fix="任务详情页「工具契约」可复制推导出的 JSON Schema，贴回 tools.json（会改变 tools_sha256，需重训）",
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
