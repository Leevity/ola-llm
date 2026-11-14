"""HF + peft 引擎：任意 ``AutoModelForCausalLM`` 小模型，LoRA 走 peft 标准格式。

与 minimind 引擎的差别：

* 底座是 transformers 目录，chat template 由任务显式声明（不猜）；
* 产物是 ``adapter_model.safetensors`` + ``adapter_config.json``；
* 训练/评测同样在子进程里跑（``hf_peft_runner.py``）。
"""

from __future__ import annotations

import os
from pathlib import Path

from .. import paths
from .. import contract as contract_pkg
from ..config import StudioConfig
from ..spec import RunSpec
from .base import EngineCommand, chat_template_env


class HFPeftEngine:
    name = "hf_peft"
    version = "0.1.0"
    supports = {"hf_transformers"}

    def prepare(self, run: RunSpec, config: StudioConfig) -> None:
        base = run.base.resolved_path()
        if not base.exists():
            raise FileNotFoundError(f"底座目录不存在: {base}")
        if not (base / "config.json").exists():
            raise FileNotFoundError(f"不是 transformers 模型目录: {base}")
        try:
            import peft  # noqa: F401
        except ImportError as exc:
            raise RuntimeError("缺少 peft：pip install peft accelerate") from exc

    def _env(self, run: RunSpec | None = None) -> dict[str, str]:
        env = dict(os.environ)
        env["TOKENIZERS_PARALLELISM"] = "false"
        env["PYTHONIOENCODING"] = "utf-8"
        env["PYTHONUNBUFFERED"] = "1"
        env["MINIMIND_STUDIO_HOME"] = str(paths.home())
        if run is not None:
            env.update(chat_template_env(run))
            env.update(contract_pkg.env_for(run.eval))
        return env

    def train_cmd(
        self, run: RunSpec, config: StudioConfig, *, probe: bool = False, resume: bool = False
    ) -> EngineCommand:
        argv = [
            config.python_exe(),
            "-m",
            "core.engines.hf_peft_runner",
            "--run-dir",
            str(run.dir()),
        ]
        if probe:
            argv.append("--probe")
        if resume:
            argv.append("--resume")
        return EngineCommand(argv=argv, cwd=paths.REPO_ROOT, env=self._env(run), label="probe" if probe else "train")

    def eval_cmd(self, run: RunSpec, config: StudioConfig) -> EngineCommand:
        argv = [
            config.python_exe(),
            "-m",
            "core.engines.hf_peft_runner",
            "--run-dir",
            str(run.dir()),
            "--mode",
            "eval",
        ]
        return EngineCommand(argv=argv, cwd=paths.REPO_ROOT, env=self._env(run), label="eval")

    def export(self, run: RunSpec, config: StudioConfig, fmt: str) -> dict:
        from .convert.export import run_export

        return run_export(run, config, [fmt])


ENGINE = HFPeftEngine()
