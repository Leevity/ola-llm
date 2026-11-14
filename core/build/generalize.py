"""泛化集：**不参与训练**的新说法，专门用来量「换个说法还认不认得」。

两台来源，离线优先：

1. 模板：用与 ``template.py`` **不相交**的前后缀围绕 catalog 的每条 example 造新说法；
   产出后强制过滤掉 ``dataset ∪ holdout`` 里已存在的文本（按 ``conversation_key`` 归一化比较）。
2. LLM（可选）：复用 ``llm_synth`` 的端点直接产出，不进审核队列（泛化集不进训练，
   人工审核没有意义）。

无论哪种来源，都保证 ``conversation_key(g)`` 与训练/留出集交集为空；凑不够就写
``shortfall``，绝不复制训练文本充数。
"""

from __future__ import annotations

import asyncio
import os
import random
import re
from pathlib import Path

from ..data import conversation_key, normalize_target_arguments, read_jsonl, target_call, to_disk_row, write_jsonl
from ..spec import TaskSpec
from .template import Intent, make_row, parse_catalog

GENERALIZATION_FILE = "generalization.jsonl"

PREFIXES = ["麻烦", "帮忙", "辛苦", "想请你", "可以帮我", "劳驾"]
SUFFIXES = ["呢", "吧", "好吗", "行不行", "谢谢啦", "一下"]


def generalization_path(task: TaskSpec) -> Path:
    return task.dir() / GENERALIZATION_FILE


def read_generalization(task: TaskSpec) -> list[dict]:
    path = generalization_path(task)
    return read_jsonl(path) if path.exists() else []


def row_label(row: dict) -> str:
    call = target_call(row["conversations"])
    return (call or {}).get("name") or "(content)"


def _known_texts(task: TaskSpec) -> set[str]:
    texts: set[str] = set()
    for name in ("dataset.jsonl", "holdout.jsonl"):
        path = task.dir() / name
        if path.exists():
            texts.update(conversation_key(r["conversations"]) for r in read_jsonl(path))
    return texts


def _candidates(example_text: str) -> list[str]:
    """与 template.py 不同顺序与新前后缀组合，尽量产出「没见过的说法」。"""
    out: list[str] = []
    for prefix in PREFIXES:
        for suffix in SUFFIXES:
            out.append(f"{prefix}{example_text}{suffix}")
            out.append(f"{example_text}{suffix}，{prefix}")
    out.append(f"{PREFIXES[-1]}，{example_text}{SUFFIXES[-1]}")
    return out


HINT_RE = re.compile(r"（([A-Za-z_][A-Za-z0-9_]*)：([^）]*)）")


def _arguments_for(intent: Intent, text: str) -> dict:
    """新说法沿用「最具体的那条」样例参数（说法变了，参数不该变）。

    必须取最长匹配：catalog 里既有 ``往下滚动页面`` 也有
    ``往下滚动页面（direction：main）``，前者是后者的前缀。按「第一个子串命中」
    取参数会把后者的标签错配成 ``{"direction": "down"}``，于是题面写着 main、
    标签却是 down——模型照题面答反而被判错。这类自相矛盾曾占泛化集的 56%。
    """
    if not intent.examples:
        return {}
    best = None
    for example in intent.examples:
        if not example.text or example.text not in text:
            continue
        if best is None or len(example.text) > len(best.text):
            best = example
    if best is None:
        best = intent.examples[0]
    return normalize_target_arguments(best.arguments)


def hint_conflicts(text: str, arguments: dict) -> list[str]:
    """题面里的槽位提示 ``（key：value）`` 与标签参数是否打架。

    泛化集是「新说法 + 老参数」，一旦二者矛盾，这条样本就变成了把正确答案判成大错的
    陷阱：模型读题面给出 value，标签却要另一个值。构建时一律丢弃这种样本。
    """
    conflicts: list[str] = []
    for key, value in HINT_RE.findall(text):
        if key in arguments and str(arguments[key]) != value:
            conflicts.append(f"{key}={value!r}≠{arguments[key]!r}")
    return conflicts


def generate_template_rows(
    task: TaskSpec,
    *,
    per_intent: int = 4,
    exclude: set[str] | None = None,
    seed: int = 42,
) -> tuple[list[dict], int]:
    """返回 ``(rows, shortfall)``；``rows`` 与 dataset/holdout 无文本交集。"""
    catalog = task.catalog_text()
    if catalog is None:
        raise ValueError(f"缺少 catalog 文件: {task.catalog_file}")
    intents = parse_catalog(catalog)
    if not intents:
        return [], 0

    seen = set(exclude or set()) | _known_texts(task)
    rng = random.Random(seed)
    rows: list[dict] = []
    shortfall = 0
    for intent in intents:
        candidates: list[str] = []
        for example in intent.examples:
            candidates.extend(_candidates(example.text))
        rng.shuffle(candidates)

        produced = 0
        for text in candidates:
            if produced >= per_intent:
                break
            key = " ".join(text.split())
            arguments = _arguments_for(intent, key)
            if hint_conflicts(key, arguments):
                # 题面提示与标签互相矛盾 = 陷阱题，宁可少一条也不要污染指标
                continue
            row = make_row(
                task.system_prompt(),
                task.tools(),
                key,
                intent.name,
                arguments,
                task.kind,
            )
            row_key = conversation_key(row["conversations"])
            if row_key in seen:
                continue
            seen.add(row_key)
            rows.append(row)
            produced += 1
        shortfall += max(0, per_intent - produced)
    return rows, shortfall


async def _llm_rows(
    task: TaskSpec, intents: list[Intent], per_intent: int, exclude: set[str]
) -> list[dict]:
    from .llm_synth import _build_messages, _extract_json_array, _post_chat
    from ..llm import preflight

    # 端点/模型名预检：不可用时由 generate_generalization 退回模板并记下原因
    cfg = preflight(task.generation.llm)
    api_key = os.environ.get(cfg.api_key_env) if cfg.api_key_env else None
    sem = asyncio.Semaphore(max(1, cfg.max_concurrency))
    seen = set(exclude)

    async def one(intent: Intent) -> list[dict]:
        async with sem:
            messages = _build_messages(intent, task, per_intent, seen)
            try:
                items = _extract_json_array(await _post_chat(cfg, messages, api_key))
            except Exception:  # noqa: BLE001 - 单意图失败只影响它的缺额
                return []
            out: list[dict] = []
            for item in items:
                if not isinstance(item, dict):
                    continue
                text = " ".join(str(item.get("text", "")).split())
                if not text:
                    continue
                raw = item.get("arguments") if isinstance(item.get("arguments"), dict) else {}
                args = {
                    k: v
                    for k, v in normalize_target_arguments(raw).items()
                    if not intent.params or k in intent.params
                }
                row = make_row(task.system_prompt(), task.tools(), text, intent.name, args, task.kind)
                key = conversation_key(row["conversations"])
                if key in seen:
                    continue
                seen.add(key)
                out.append(row)
                if len(out) >= per_intent:
                    break
            return out

    results = await asyncio.gather(*(one(i) for i in intents), return_exceptions=True)
    rows: list[dict] = []
    for result in results:
        if isinstance(result, Exception):
            continue
        rows.extend(result)
    return rows


def generate_generalization(
    task: TaskSpec,
    *,
    per_intent: int = 4,
    mode: str = "template",
    seed: int = 42,
    write: bool = True,
) -> dict:
    """生成（并默认落盘）泛化集，返回 ``{rows, per_intent, shortfall, source}``。"""
    catalog = task.catalog_text()
    if catalog is None:
        raise ValueError(f"缺少 catalog 文件: {task.catalog_file}")
    intents = parse_catalog(catalog)
    exclude = _known_texts(task)

    rows, _ = generate_template_rows(task, per_intent=per_intent, exclude=exclude, seed=seed)
    source = "template"
    llm_error: str | None = None

    if mode == "llm" and intents:
        try:
            produced = asyncio.run(_llm_rows(task, intents, per_intent, exclude))
        except Exception as exc:  # noqa: BLE001 - 没有端点时退回纯模板
            produced = []
            llm_error = str(exc)
        if produced:
            source = "llm"
            counts: dict[str, int] = {}
            for row in produced:
                label = row_label(row)
                counts[label] = counts.get(label, 0) + 1
            # LLM 没凑够的意图用模板补齐
            fillers = [row for row in rows if counts.get(row_label(row), 0) < per_intent]
            rows = produced + fillers

    counts = {}
    for row in rows:
        label = row_label(row)
        counts[label] = counts.get(label, 0) + 1
    shortfall = sum(max(0, per_intent - counts.get(i.name, 0)) for i in intents)

    if write:
        write_jsonl(generalization_path(task), (to_disk_row(row["conversations"]) for row in rows))
    return {"rows": len(rows), "per_intent": per_intent, "shortfall": shortfall, "source": source, "error": llm_error}


def remove_from_generalization(task: TaskSpec, texts: set[str]) -> int:
    """审核把同句样本并进训练集后，把它从泛化集删掉，避免指标污染。"""
    if not texts:
        return 0
    rows = read_generalization(task)
    if not rows:
        return 0
    kept = [row for row in rows if conversation_key(row["conversations"]) not in texts]
    removed = len(rows) - len(kept)
    if removed:
        write_jsonl(generalization_path(task), (to_disk_row(row["conversations"]) for row in kept))
    return removed


def generalization_summary(task: TaskSpec) -> dict:
    rows = read_generalization(task)
    counts: dict[str, int] = {}
    for row in rows:
        label = row_label(row)
        counts[label] = counts.get(label, 0) + 1
    return {
        "rows": len(rows),
        "per_intent": dict(sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))),
    }
