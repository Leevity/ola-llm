"""Studio 配置：``~/.minimind-studio/config.yaml``，首次运行自动写默认值。

host 不是回环地址时必须配置 token（服务端会强制 Bearer 鉴权）。
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field

from . import paths
from .spec import dump_yaml, load_yaml

DEFAULTS = {
    "host": "127.0.0.1",
    "port": 8730,
    "token": None,
    "minimind_repo": "",  # 空 = 运行时自动探测，避免写死某台机器的绝对路径
    "llama_cpp_dir": None,
    "max_workers": 1,
    "max_queue": 8,
    "infer_timeout_s": 300.0,
    # 子进程超时（秒）。0 或 None = 不限制；训练默认 4h，足以覆盖 30 epochs。
    "probe_timeout_s": 600.0,
    "train_timeout_s": 14400.0,
    "eval_timeout_s": 3600.0,
    "python": None,
}

LOOPBACK_HOSTS = {"127.0.0.1", "localhost", "::1"}


def default_repo() -> str:
    """首次生成 config.yaml 时的仓库探测顺序：环境变量 → repo 同级 → ~/minimind。

    不再把 ``D:\\llm\\minimind`` 写进默认值：换机器后那条路径必然失效。
    """
    env = os.environ.get("MINIMIND_STUDIO_REPO")
    if env:
        return env
    for candidate in (
        paths.REPO_ROOT.parent / "minimind",
        paths.REPO_ROOT / "minimind",
        Path.home() / "minimind",
    ):
        if (candidate / "model" / "model_minimind.py").exists():
            return str(candidate)
    return str(paths.REPO_ROOT.parent / "minimind")


class StudioConfig(BaseModel):
    host: str = "127.0.0.1"
    port: int = 8730
    token: str | None = None
    minimind_repo: str = ""
    llama_cpp_dir: str | None = None
    max_workers: int = 1
    max_queue: int = 8
    infer_timeout_s: float = 300.0
    probe_timeout_s: float = 600.0
    train_timeout_s: float = 14400.0
    eval_timeout_s: float = 3600.0
    python: str | None = None

    # -- 派生路径 ---------------------------------------------------------- #
    @property
    def is_remote(self) -> bool:
        return self.host not in LOOPBACK_HOSTS

    def python_exe(self) -> str:
        return self.python or sys.executable

    def repo_path(self) -> Path:
        configured = paths.expand_home(self.minimind_repo) if self.minimind_repo else None
        if configured and (configured / "model" / "model_minimind.py").exists():
            return configured
        detected = Path(default_repo())
        if (detected / "model" / "model_minimind.py").exists():
            return detected
        # 配置路径已失效（换机器/移动仓库）时至少给出可诊断的目标，而不是静默用错目录
        return configured or detected

    @property
    def minimind_model_dir(self) -> Path:
        return self.repo_path() / "model"

    @property
    def minimind_out_dir(self) -> Path:
        return self.repo_path() / "out"

    def effective_token(self) -> str | None:
        return self.token or os.environ.get("MINIMIND_STUDIO_TOKEN") or None

    def llama_cpp_convert_script(self) -> Path | None:
        if not self.llama_cpp_dir:
            return None
        base = paths.expand_home(self.llama_cpp_dir)
        for name in ("convert_hf_to_gguf.py", "convert_hf_to_gguf.py".lower()):
            candidate = base / name
            if candidate.exists():
                return candidate
        return None

    def llama_quantize_bin(self) -> Path | None:
        if not self.llama_cpp_dir:
            return None
        base = paths.expand_home(self.llama_cpp_dir)
        for rel in ("build/bin/llama-quantize.exe", "build/bin/llama-quantize", "llama-quantize.exe"):
            candidate = base / rel
            if candidate.exists():
                return candidate
        return None


def load() -> StudioConfig:
    path = paths.config_path()
    if not path.exists():
        paths.ensure_layout()
        defaults = {**DEFAULTS, "minimind_repo": default_repo()}
        dump_yaml(defaults, path)
        return StudioConfig.model_validate(defaults)
    data = {**DEFAULTS, **(load_yaml(path) or {})}
    config = StudioConfig.model_validate(data)
    overrides = {
        "host": os.environ.get("MINIMIND_STUDIO_HOST"),
        "port": os.environ.get("MINIMIND_STUDIO_PORT"),
        "minimind_repo": os.environ.get("MINIMIND_STUDIO_REPO"),
    }
    for key, value in overrides.items():
        if value:
            setattr(config, key, int(value) if key == "port" else value)
    if os.environ.get("MINIMIND_STUDIO_TOKEN"):
        config.token = os.environ["MINIMIND_STUDIO_TOKEN"]
    return config


def save(config: StudioConfig) -> None:
    dump_yaml(config.model_dump(mode="json"), paths.config_path())
