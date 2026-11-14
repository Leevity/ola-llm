"""数据集构建流水线：模板展开 / LLM 合成 / 历史 jsonl 导入。

构建产物是**三份互不重叠**的文件：

* ``dataset.jsonl``：训练集（切掉 holdout 之后的部分）；
* ``holdout.jsonl``：从数据集里分层抽出的留出集，只用于评测；
* ``generalization.jsonl``：模板/LLM 造出的新说法，只用于评测。

切分是确定性的，重复 build 不会漂移；三者文本交集恒为空。
"""

from __future__ import annotations

import json
from pathlib import Path

from ..data import conversation_key, normalize_row, read_jsonl
from ..spec import TaskSpec, sha256_file
from ..tokens import TokenizerAdapter
from . import generalize, mistakes, review, split, writer
from .template import catalog_from_jsonl, expand, parse_catalog

# build.json 的口径版本。改动切分 / 泛化集的生成方式时必须 +1，
# 否则「任务目录是旧代码建的」这件事完全不可见——曾经因此让 generalization.jsonl
# 一直是 0 行而没人发现（verify_pipeline 会复用已存在的任务，不会重建）。
BUILD_VERSION = 2


def _tokenizer_for(task: TaskSpec, tokenizer_dir: Path | str | TokenizerAdapter) -> TokenizerAdapter:
    if isinstance(tokenizer_dir, TokenizerAdapter):
        return tokenizer_dir
    return TokenizerAdapter.from_dir(tokenizer_dir)


def _finalize(
    task: TaskSpec,
    rows: list[dict],
    tokenizer_dir: Path | str | TokenizerAdapter,
    source: str,
    extra: dict,
    *,
    seed: int,
) -> dict:
    """把候选池切成 train / holdout，落盘，再造泛化集，最后写 build.json。"""
    generation = task.generation
    train, holdout = split.split_rows(rows, ratio=generation.holdout_ratio, seed=seed)
    path = writer.write_dataset(task, train)
    split.write_holdout(task, holdout)

    # 泛化集依赖 catalog 的例句。历史 jsonl 导入时 catalog 往往还不存在
    # （rebuild_catalog_from_dataset 在 _finalize 之后才跑），旧实现直接跳过并删掉
    # 残留文件，导致 generalization.jsonl 恒为 0、release_gate 永远 missing。
    # 这里就地补建 catalog，让所有导入入口（CLI / API / bootstrap）都拿到三段数据。
    generalization: dict = {"rows": 0, "shortfall": 0, "source": None}
    if generation.generalization_per_intent > 0:
        try:
            if task.catalog_text() is None:
                rebuild_catalog_from_dataset(task, limit_per_intent=12)
            generalization = generalize.generate_generalization(
                task, per_intent=generation.generalization_per_intent, seed=seed
            )
        except Exception as exc:  # noqa: BLE001 - 泛化集失败不该毁掉训练集
            generalization = {"rows": 0, "shortfall": 0, "source": None, "error": str(exc)}
    else:
        # 明确关闭泛化集时才清掉残留文件，避免评测里出现来源不明的样本
        stale = generalize.generalization_path(task)
        if stale.exists():
            stale.unlink()

    tokenizer = _tokenizer_for(task, tokenizer_dir)
    from ..check import build_stats

    stats = build_stats(task, train, tokenizer)
    summary = {
        "build_version": BUILD_VERSION,
        "train_rows": len(train),
        "holdout_rows": len(holdout),
        "generalization_rows": generalization["rows"],
        "generalization_shortfall": generalization["shortfall"],
        "generalization_source": generalization["source"],
        "generalization_error": generalization.get("error"),
    }
    writer.write_build_report(task, stats, source, {**extra, **summary})
    return {
        "source": source,
        "dataset": str(path),
        "sha256": sha256_file(path),
        **stats,
        **summary,
    }


def build_from_template(
    task: TaskSpec,
    tokenizer_dir: Path | str | TokenizerAdapter,
    *,
    merged_with_existing: bool = False,
    seed: int = 42,
) -> dict:
    catalog = task.catalog_text()
    if catalog is None:
        raise ValueError(f"缺少 catalog 文件: {task.catalog_file}")
    rows = expand(
        system_prompt=task.system_prompt(),
        tools=task.tools(),
        catalog_text=catalog,
        variants_per_intent=task.generation.variants_per_intent,
        param_samples_per_intent=task.generation.param_samples_per_intent,
        unknown_min=task.generation.unknown_min,
        kind=task.kind,
        seed=seed,
    )
    if merged_with_existing:
        # train + holdout 一起回到候选池重切，保证结果确定且两侧无交集
        rows = rows + review.dataset_rows(task) + split.read_holdout(task)
    rows, dropped = writer.merge_rows(rows)
    return _finalize(
        task,
        rows,
        tokenizer_dir,
        "template",
        {"intents_in_catalog": len(parse_catalog(catalog)), "deduplicated": dropped},
        seed=seed,
    )


async def build_from_llm(
    task: TaskSpec,
    tokenizer_dir: Path | str,
    *,
    per_intent: int | None = None,
    seed: int = 42,
    queue_only: bool = True,
) -> dict:
    catalog = task.catalog_text()
    if catalog is None:
        raise ValueError(f"缺少 catalog 文件: {task.catalog_file}")
    intents = parse_catalog(catalog)
    target = per_intent or task.generation.param_samples_per_intent
    from .llm_synth import synthesize

    rows = await synthesize(task, intents, target, seed=seed)
    added = review.add_candidates(task, rows, source="llm")
    if not queue_only:
        review.apply_decisions(task, accept=[i.id for i in review.load_queue(task) if i.status == "pending"])
    stats = review.queue_stats(task)
    return {"source": "llm", "generated": len(rows), "queued": added, **stats}


def import_jsonl(task: TaskSpec, source: Path, tokenizer_dir: Path | str, *, seed: int = 42) -> dict:
    rows = [normalize_row(r) for r in read_jsonl(source)]
    if not rows:
        raise ValueError("源文件为空")
    merged, dropped = writer.merge_rows(rows)
    return _finalize(
        task,
        merged,
        tokenizer_dir,
        "jsonl",
        {"imported_from": str(source), "deduplicated": dropped},
        seed=seed,
    )


def rebuild_catalog_from_dataset(task: TaskSpec, limit_per_intent: int = 24) -> Path:
    """把 ``tasks/<id>/dataset.jsonl`` 反推成 catalog.md（首次导入历史数据时用）。"""
    path = task.dir() / "dataset.jsonl"
    text = catalog_from_jsonl(path, limit_per_intent)
    target = task.dir() / (task.catalog_file or "catalog.md")
    target.write_text(text, encoding="utf-8")
    return target


def read_build_report(task: TaskSpec) -> dict | None:
    path = task.dir() / "build.json"
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))
