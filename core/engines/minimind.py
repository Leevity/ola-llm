"""minimind 引擎：准备 run 目录、拼子进程命令、导出产物。"""

from __future__ import annotations

import os
import sys
from pathlib import Path

from .. import paths
from ..config import StudioConfig
from ..spec import RunSpec
from .. import contract as contract_pkg
from .base import CHAT_TEMPLATE_FILE, EngineCommand, chat_template_env


class MiniMindEngine:
    name = "minimind"
    version = "0.1.0"
    supports = {"minimind_native", "hf_transformers"}

    # -- 准备 -------------------------------------------------------------- #
    def prepare(self, run: RunSpec, config: StudioConfig) -> None:
        repo = config.repo_path()
        if not (repo / "model" / "model_minimind.py").exists():
            raise FileNotFoundError(f"minimind 仓库不完整: {repo}")
        base = run.base.resolved_path()
        if not base.exists():
            raise FileNotFoundError(f"底座权重不存在: {base}")
        if run.hyperparams.max_seq_len < 64:
            raise ValueError("max_seq_len 过小")
        if run.dataset.sha256:
            from ..spec import sha256_file

            actual = sha256_file(run.dir() / run.dataset.file)
            if actual != run.dataset.sha256:
                raise ValueError("数据集在创建 run 之后被改动，请重新创建 run")

    # -- 子进程 ------------------------------------------------------------ #
    def _base_env(self) -> dict[str, str]:
        env = dict(os.environ)
        env["TOKENIZERS_PARALLELISM"] = "false"
        env["PYTHONIOENCODING"] = "utf-8"
        env["PYTHONUNBUFFERED"] = "1"
        env["MINIMIND_STUDIO_HOME"] = str(paths.home())
        return env

    def train_cmd(
        self, run: RunSpec, config: StudioConfig, *, probe: bool = False, resume: bool = False
    ) -> EngineCommand:
        repo = config.repo_path()
        env = {**self._base_env(), **chat_template_env(run)}
        env["MINIMIND_STUDIO_REPO"] = str(repo)
        argv = [
            config.python_exe(),
            "-m",
            "core.engines.minimind_runner",
            "--run-dir",
            str(run.dir()),
            "--repo",
            str(repo),
        ]
        if probe:
            argv.append("--probe")
        if resume:
            argv.append("--resume")
        return EngineCommand(argv=argv, cwd=paths.REPO_ROOT, env=env, label="probe" if probe else "train")

    def eval_cmd(self, run: RunSpec, config: StudioConfig) -> EngineCommand:
        repo = config.repo_path()
        env = {**self._base_env(), **chat_template_env(run), **contract_pkg.env_for(run.eval)}
        env["MINIMIND_STUDIO_REPO"] = str(repo)
        argv = [
            config.python_exe(),
            "-m",
            "core.engines.minimind_eval_runner",
            "--run-dir",
            str(run.dir()),
            "--repo",
            str(repo),
        ]
        return EngineCommand(argv=argv, cwd=paths.REPO_ROOT, env=env, label="eval")

    # -- 导出 -------------------------------------------------------------- #
    def export(self, run: RunSpec, config: StudioConfig, fmt: str) -> dict:
        from .convert.export import run_export

        return run_export(run, config, [fmt])


ENGINE = MiniMindEngine()


def get_engine(name: str):
    if name in ("minimind", "auto"):
        return ENGINE
    if name in ("hf_peft", "hf"):
        from .hf_peft import ENGINE as HF_ENGINE

        return HF_ENGINE
    raise ValueError(f"未知引擎: {name}")


def resolve_engine_name(base_format: str, requested: str | None = None) -> str:
    if requested and requested not in ("auto",):
        return "hf_peft" if requested in ("hf", "hf_peft") else requested
    return "minimind" if base_format == "minimind_pth" else "hf_peft"


def python_module_argv(config: StudioConfig, module: str, *args: str) -> list[str]:
    return [config.python_exe(), "-m", module, *args]


def ensure_repo_on_path(repo: Path) -> None:
    if str(repo) not in sys.path:
        sys.path.insert(0, str(repo))
