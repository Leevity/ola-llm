"""引擎适配层协议。

服务进程不 import torch：引擎只负责「准备 + 拼子进程命令 + 解析产物」，
真正的训练/评测在 ``*_runner.py`` 子进程里跑，跑完显存立刻归还。
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from ..config import StudioConfig
from ..spec import RunSpec

CHAT_TEMPLATE_ENV = "MINIMIND_STUDIO_CHAT_TEMPLATE"
CHAT_TEMPLATE_FILE = "chat_template.jinja"


@dataclass
class EngineCommand:
    argv: list[str]
    cwd: Path
    env: dict[str, str] = field(default_factory=dict)
    label: str = ""


@dataclass
class ProbeResult:
    ok: bool
    peak_vram_mb: int | None = None
    total_vram_mb: int | None = None
    message: str = ""
    suggested: dict = field(default_factory=dict)


@runtime_checkable
class Engine(Protocol):
    name: str
    supports: set[str]

    def prepare(self, run: RunSpec, config: StudioConfig) -> None: ...

    def train_cmd(
        self, run: RunSpec, config: StudioConfig, *, probe: bool = False, resume: bool = False
    ) -> EngineCommand: ...

    def eval_cmd(self, run: RunSpec, config: StudioConfig) -> EngineCommand: ...

    def export(self, run: RunSpec, config: StudioConfig, fmt: str) -> dict: ...


# --------------------------------------------------------------------------- #
# chat template 覆盖（任务声明 → run 目录固化 → 子进程读取）
# --------------------------------------------------------------------------- #
def materialize_chat_template(run: RunSpec) -> Path | None:
    """把任务声明的 chat template 复制进 run 目录，返回该文件（没有声明时返回 None）。

    固化进 run 目录的理由和 ``dataset.jsonl`` 一样：run 目录就是这次训练的全部真相，
    事后改任务里的模板文件不该悄悄改变已完成的 run 的可复现性。
    """
    from ..spec import TaskSpec

    target = run.dir() / CHAT_TEMPLATE_FILE
    try:
        task = TaskSpec.load(run.task_id)
        text = task.chat_template_override()
    except (FileNotFoundError, ValueError, OSError):
        text = None
    if not text:
        if target.exists():
            target.unlink()
        return None
    target.write_text(text, encoding="utf-8")
    return target


def chat_template_env(run: RunSpec) -> dict[str, str]:
    path = run.dir() / CHAT_TEMPLATE_FILE
    if not path.exists():
        return {}
    return {CHAT_TEMPLATE_ENV: str(path)}


def _read_template(candidate: str | Path | None) -> str | None:
    if not candidate:
        return None
    path = Path(candidate)
    if not path.is_file():
        return None
    try:
        text = path.read_text(encoding="utf-8")
    except OSError:
        return None
    return text if text.strip() else None


def apply_chat_template(tokenizer: Any, run_dir: str | Path | None = None) -> bool:
    """子进程侧：把 run 目录（或环境变量指向）的模板装到 tokenizer 上。

    返回 True 表示确实覆盖了底座自带模板，调用方可据此打日志。
    """
    text = _read_template(Path(run_dir) / CHAT_TEMPLATE_FILE if run_dir else None)
    if text is None:
        text = _read_template(os.environ.get(CHAT_TEMPLATE_ENV))
    if text is None:
        return False
    tokenizer.chat_template = text
    return True
