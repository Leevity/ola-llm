"""组合指纹与幂等判定。

一个 run 的指纹 = f(任务契约, 数据集内容, 底座权重, 超参, 引擎)。任何一项变化都必须重训，
否则「同一个 run」实际上换了训练条件。
"""

from __future__ import annotations

import hashlib
import json
from typing import Any

from .spec import BaseRef, HyperParams, RunSpec, TaskSpec


def _canon(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def task_contract(task: TaskSpec) -> dict:
    """只纳入真正影响训练结果的字段：提示词、工具表、目录、检查阈值、chat 配置。"""
    from .spec import sha256_text

    return {
        "id": task.id,
        "kind": task.kind,
        "base": task.base,
        "system_prompt_sha256": sha256_text(task.system_prompt()) if task.exists_system_prompt() else None,
        "tools_sha256": task.tools_sha256() if task.exists_tools() else None,
        "catalog_sha256": (
            sha256_text(task.catalog_text()) if task.catalog_text() is not None else None
        ),
        "chat": task.chat.model_dump(mode="json"),
        "checks": task.checks.model_dump(mode="json"),
    }


def run_fingerprint(
    task: TaskSpec,
    dataset_sha256: str,
    base: BaseRef,
    hyperparams: HyperParams,
    engine: str,
) -> str:
    payload = {
        "v": 1,
        "task": task_contract(task),
        "dataset": dataset_sha256,
        "base": {
            "name": base.name,
            "sha256": base.sha256,
            "format": base.format,
            "hidden_size": base.hidden_size,
            "num_hidden_layers": base.num_hidden_layers,
            "use_moe": base.use_moe,
        },
        "hyperparams": hyperparams.model_dump(mode="json"),
        "engine": engine,
    }
    return hashlib.sha256(_canon(payload).encode()).hexdigest()


def build_fingerprint(task: TaskSpec, source: str, extra: dict | None = None) -> str:
    from .spec import sha256_text

    payload = {
        "v": 1,
        "task": task_contract(task),
        "generation": task.generation.model_dump(mode="json"),
        "source": source,
        "extra": extra or {},
    }
    return hashlib.sha256(_canon(payload).encode()).hexdigest()


def matches(spec: RunSpec, fingerprint: str) -> bool:
    return bool(spec.fingerprint) and spec.fingerprint == fingerprint
