"""组合指纹与幂等判定。

一个 run 的指纹 = f(任务契约, 数据集内容, 底座权重 + tokenizer + chat template,
超参, 评测解码参数, 引擎)。任何一项变化都必须重训，否则「同一个 run」
实际上换了训练条件却复用了旧权重。

v2 补上了 v1 漏掉的四类「决定 token 序列 / 决定分数」的要素：

* 底座自带或任务覆盖的 ``chat_template`` 内容；
* tokenizer 目录里所有相关文件的组合 sha256；
* HF/PEFT 的 ``lora_alpha`` / ``lora_dropout`` / ``target_modules``（已进 HyperParams）；
* 评测解码参数 ``EvalParams``（温度、max_new_tokens、seed）。
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from .spec import BaseRef, EvalParams, HyperParams, RunSpec, TaskSpec

FINGERPRINT_VERSION = 2


def _canon(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _chat_template_override_sha(task: TaskSpec) -> str | None:
    from .spec import sha256_text

    try:
        text = task.chat_template_override()
    except (FileNotFoundError, OSError):
        return None
    return sha256_text(text) if text is not None else None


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
        # 只存 ``chat.template`` 的文件名是不够的：文件内容改了，渲染出的
        # token 序列就变了，必须让旧权重失效。
        "chat_template_override_sha256": _chat_template_override_sha(task),
        "checks": task.checks.model_dump(mode="json"),
    }


def _base_chat_template_sha(base: BaseRef) -> str | None:
    from .spec import sha256_file

    if not base.tokenizer_path:
        return None
    path = Path(base.tokenizer_path) / "chat_template.jinja"
    return sha256_file(path) if path.is_file() else None


def _tokenizer_sha(base: BaseRef) -> str | None:
    from .tokens import tokenizer_fingerprint

    if not base.tokenizer_path or not Path(base.tokenizer_path).is_dir():
        return None
    try:
        return tokenizer_fingerprint(Path(base.tokenizer_path))
    except OSError:
        return None


def run_fingerprint(
    task: TaskSpec,
    dataset_sha256: str,
    base: BaseRef,
    hyperparams: HyperParams,
    engine: str,
    eval_params: EvalParams | None = None,
) -> str:
    payload = {
        "v": FINGERPRINT_VERSION,
        "task": task_contract(task),
        "dataset": dataset_sha256,
        "base": {
            "name": base.name,
            "sha256": base.sha256,
            "format": base.format,
            "hidden_size": base.hidden_size,
            "num_hidden_layers": base.num_hidden_layers,
            "use_moe": base.use_moe,
            "tokenizer_path": base.tokenizer_path,
            "tokenizer_sha256": _tokenizer_sha(base),
            "chat_template_sha256": _base_chat_template_sha(base),
        },
        "hyperparams": hyperparams.model_dump(mode="json"),
        "eval": (eval_params or EvalParams()).model_dump(mode="json"),
        "engine": engine,
    }
    return hashlib.sha256(_canon(payload).encode()).hexdigest()


def build_fingerprint(task: TaskSpec, source: str, extra: dict | None = None) -> str:
    payload = {
        "v": FINGERPRINT_VERSION,
        "task": task_contract(task),
        "generation": task.generation.model_dump(mode="json"),
        "source": source,
        "extra": extra or {},
    }
    return hashlib.sha256(_canon(payload).encode()).hexdigest()


def matches(spec: RunSpec, fingerprint: str) -> bool:
    return bool(spec.fingerprint) and spec.fingerprint == fingerprint
