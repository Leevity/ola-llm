"""重建工具契约存档并扩充带参样本。

背景：``templates/tool-call-router/tools.json`` 是 64M 模型在 2900 token 预算下的
**精简契约**（只有 name + 短 description）。完整 51 工具的 JSON Schema 会让 tools 表
从 2295 tokens 涨到 5293 tokens，直接击穿预算 —— 上游 build_router_data.py 里那段
注释说明了这是刻意取舍，不能把 schema 原样贴回去。

因此参数抽取能力只能靠**带参训练样本**来教。原始 371 条里带参的只有 86 条，
50 个参数名多数只出现 1~2 次。本脚本：

1. 把完整契约（含 properties / required）导出到 ``docs/tool-contract-full.json``；
2. 以 ``legacy/scripts/build_router_data.py`` 的 ``FEATURES`` 参数样例为种子，
   替换参数值生成新句，把每个参数名的带参样本补到 ``MIN_PER_KEY`` 条；
3. 输出 ``legacy/data/sft_router_v2.jsonl``，tools 表保持精简版不变。

用法（在仓库根目录）：``python tools/augment_router_data.py``
"""

from __future__ import annotations

import importlib.util
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LEGACY_SCRIPT = ROOT / "legacy" / "scripts" / "build_router_data.py"
SOURCE_DATA = ROOT / "legacy" / "data" / "sft_router.jsonl"
OUT_DATA = ROOT / "legacy" / "data" / "sft_router_v2.jsonl"
OUT_CONTRACT = ROOT / "docs" / "tool-contract-full.json"
MIN_PER_KEY = 14  # 留出 holdout 切分（长尾类切 ~2 条）后仍 >= 10 条的余量

# 每个参数名的候选值；未列出的按类型用通用池。值必须能在句子里自然出现。
VALUE_POOL: dict[str, list] = {
    "file_path": ["src/app.ts", "docs/guide.md", "package-lock.json", "web/vite.config.ts", "README.md", "src/utils/format.py", "tests/test_api.py", "config/settings.json", "main.rs", ".env.example"],
    "notebook_path": ["train.ipynb", "eda.ipynb", "report.ipynb", "scratch.ipynb", "model.ipynb"],
    "path": ["src", "docs", "tests", "web/src", "dist", ".", "scripts", "assets"],
    "pattern": ["**/*.py", "**/*.tsx", "**/test_*.py", "**/*.json", "TODO", "authToken", "console.error", "fetch("],
    "command": ["npm run build", "git status", "python main.py", "pytest -q", "npm run dev", "git log --oneline", "node -v", "npm test"],
    "query": ["Rust 入门教程", "transformer 原理", "Node.js 版本对比", "SQLite 索引优化", "CSS grid 布局"],
    "url": ["https://example.com", "https://docs.python.org", "https://react.dev", "https://github.com"],
    "old_string": ["console.log", "version 1.0", "# Ola", "import React"],
    "new_string": ["logger.info", "version 2.0", "# Ola Desktop", "import * as React"],
    "content": ["hello world", "会议纪要", "TODO: 补测试", "{}"],
    "selector": ["#submit", ".login-form", "button.primary", "input[name=q]"],
    "text": ["hello", "搜索关键词", "用户名", "备注内容"],
    "title": ["修复登录问题", "整理数据", "写周报", "补充单测"],
    "description": ["监控构建输出", "跟踪开发服务器", "委派代码审查"],
    "prompt": ["每天生成日报", "检查构建状态", "汇总昨日提交"],
    "objective": ["完成迁移", "把覆盖率提到 80%", "交付 v1"],
    "status": ["completed", "in_progress", "blocked"],
    "mode": ["insert", "delete", "replace"],
    "cell_type": ["code", "markdown", "raw"],
    "format": ["markdown", "text", "html"],
    "output_mode": ["content", "files_with_matches", "count"],
    "direction": ["up", "down"],
    "action": ["goto", "back", "forward", "refresh"],
    "schedule": [{"kind": "every", "expr": "1h"}, {"kind": "at", "at": "2026-01-01T09:00"}],
    "patch": [{"enabled": False}, {"schedule": {"kind": "every", "expr": "2h"}}],
    "urls": [["https://a.com", "https://b.com"], ["https://one.dev", "https://two.dev"]],
    "ignore": [["dist"], ["node_modules", "dist"], ["*.log"]],
    "type": ["info", "warning", "error"],
    "scope": ["global", "project", "both"],
}
STR_FALLBACK = ["alpha", "beta", "gamma", "delta", "main", "demo", "sample", "alpha2", "beta2", "gamma2", "delta2", "main2"]
INT_FALLBACK = [1, 2, 3, 5, 10, 20, 42, 50, 100, 200, 7, 9]
VARIANT_PREFIX = ["", "请", "麻烦", "帮我", "能不能", "顺便", "现在", "稍后", "先", "再", "另外", "还有", "记得", "尝试"]


def _load_legacy_module():
    spec = importlib.util.spec_from_file_location("build_router_data", LEGACY_SCRIPT)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _values_for(key: str, observed: list) -> list:
    pool = list(VALUE_POOL.get(key, []))
    for value in observed:
        if value not in pool:
            pool.append(value)
    sample = pool[0] if pool else None
    if isinstance(sample, bool):
        return [True, False] * 8
    if isinstance(sample, int):
        return INT_FALLBACK + pool
    if isinstance(sample, list):
        return pool + [[v] for v in STR_FALLBACK]
    if isinstance(sample, dict):
        return pool + [{"value": v} for v in STR_FALLBACK]
    return pool + STR_FALLBACK


def _call(row: dict) -> dict:
    return json.loads(row["conversations"][-1]["tool_calls"])[0]


def _make_row(system: dict, text: str, name: str, args: dict) -> dict:
    return {
        "conversations": [
            system,
            {"role": "user", "content": text},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": json.dumps([{"name": name, "arguments": args}], ensure_ascii=False),
            },
        ]
    }


def main() -> None:
    legacy = _load_legacy_module()
    contract = [
        {"name": t["function"]["name"], **{k: v for k, v in t["function"].items() if k != "name"}}
        for t in legacy.TOOLS
    ]
    OUT_CONTRACT.parent.mkdir(parents=True, exist_ok=True)
    OUT_CONTRACT.write_text(
        json.dumps(contract, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    properties = {
        item["name"]: list((item.get("parameters") or {}).get("properties", {}).keys())
        for item in contract
    }

    rows = [json.loads(line) for line in SOURCE_DATA.read_text(encoding="utf-8").splitlines() if line.strip()]
    system = dict(rows[0]["conversations"][0])
    seen_texts = {
        next(m["content"] for m in r["conversations"] if m["role"] == "user") for r in rows
    }

    counts: Counter = Counter()
    observed: dict[str, list] = {}
    for row in rows:
        for key, value in (_call(row).get("arguments") or {}).items():
            counts[key] += 1
            observed.setdefault(key, []).append(value)

    # 只对「真实样本里出现过的参数名」做补齐。完整契约里还有一些声明了、
    # 但业务上从未在任何例句里用过的参数（hidden / maxDepth / timeout ...），
    # 为它们硬造句子只会污染分布 —— 单独在报告里列出缺样本清单。
    seed_keys = {
        key
        for feature in legacy.FEATURES.values()
        for _phrase, args in feature.get("samples", [])
        for key in args
    }
    target_keys = set(observed) | seed_keys
    declared_keys = {key for keys in properties.values() for key in keys}
    uncovered = sorted(declared_keys - target_keys)

    added = 0
    for intent, feature in legacy.FEATURES.items():
        seeds = list(feature.get("samples", []))
        if not seeds:
            continue
        # 先筛出真正带这个参数的例句，再在它们上面轮换；旧逻辑在全部 seeds 里
        # 盲找，长尾参数往往 200 次 guard 内都凑不够 MIN_PER_KEY 条。
        for key in [k for k in properties.get(intent, []) if k in target_keys]:
            key_seeds = [(phrase, args) for phrase, args in seeds if key in args]
            if not key_seeds:
                continue
            values = _values_for(key, observed.get(key, []))
            cursor = 0
            guard = 0
            while counts[key] < MIN_PER_KEY and guard < 400:
                guard += 1
                phrase, args = key_seeds[(cursor // max(1, len(values))) % len(key_seeds)]
                new_value = values[cursor % len(values)]
                cursor += 1
                old_value = args[key]
                new_args = dict(args)
                new_args[key] = new_value
                old_str = str(old_value)
                # 前缀按「值轮完一圈」递进，两条分支都要用：旧实现只在
                # 「值没出现在句子里」时加前缀，把可生成的唯一句数锁死在值池大小上。
                prefix = VARIANT_PREFIX[(cursor // max(1, len(values))) % len(VARIANT_PREFIX)]
                if old_str and old_str in phrase and isinstance(old_value, (str, int, float)):
                    text = f"{prefix}{phrase.replace(old_str, str(new_value), 1)}"
                else:
                    # 值没出现在句子里时补一句显式参数说明，保证标签有文本依据
                    text = f"{prefix}{phrase}（{key}：{new_value}）"
                if text in seen_texts:
                    continue
                seen_texts.add(text)
                rows.append(_make_row(system, text, intent, new_args))
                added += 1
                for k in new_args:
                    counts[k] += 1

    # 写回前再核一次：每个参数名的真实出现次数
    final_counts: Counter = Counter()
    for row in rows:
        for key in (_call(row).get("arguments") or {}):
            final_counts[key] += 1
    with_params = sum(1 for r in rows if _call(r).get("arguments"))

    OUT_DATA.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8"
    )

    keys = sorted(target_keys)
    print(f"完整契约: {OUT_CONTRACT.relative_to(ROOT)} ({len(contract)} 个工具)")
    print(f"数据集  : {OUT_DATA.relative_to(ROOT)}")
    print(f"样本    : {len(rows)} 条（新增 {added}），带参 {with_params} 条 = {with_params / len(rows):.1%}")
    rare = sorted({k: final_counts[k] for k in keys}.items(), key=lambda kv: kv[1])[:8]
    print(f"参数名  : 目标 {len(keys)} 种，最少出现 {rare[0][1]} 次；最少 8 个 = {rare}")
    print(f"契约声明但无样本的参数名 {len(uncovered)} 个（不硬造句子）: {uncovered[:12]}...")
    short = [k for k in keys if final_counts[k] < MIN_PER_KEY]
    assert not short, "仍有参数名样本不足: " + str(short[:10])
    assert len(seen_texts) == len(rows), "用户文本出现重复"


if __name__ == "__main__":
    main()
