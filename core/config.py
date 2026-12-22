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
    "llm_endpoint": None,
    "llm_model": None,
    "llm_timeout_s": None,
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
    # LLM 数据合成：留空则用任务里的 generation.llm，并可由环境变量覆盖
    llm_endpoint: str | None = None
    llm_model: str | None = None
    llm_timeout_s: float | None = None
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
        return (
            os.environ.get("OLA_LLM_API_TOKEN")
            or self.token
            or os.environ.get("MINIMIND_STUDIO_TOKEN")
            or None
        )

    def llama_cpp_root(self) -> Path | None:
        """定位 llama.cpp 仓库：显式配置 → 环境变量 → 常见安装位置。

        以前只有 ``llama_cpp_dir`` 一条路，漏配就整条 GGUF/Ollama 链路不可用，
        而 ``export_runner`` 只看环境变量，导致「配置写了但子进程读不到」。
        """
        candidates: list[Path] = []
        if self.llama_cpp_dir:
            candidates.append(paths.expand_home(self.llama_cpp_dir))
        env = os.environ.get("MINIMIND_STUDIO_LLAMA_CPP")
        if env:
            candidates.append(paths.expand_home(env))
        candidates += [
            paths.REPO_ROOT.parent / "llama.cpp",
            paths.home() / "llama.cpp",  # HOME 可被 MINIMIND_STUDIO_HOME 覆盖
            paths.expand_home("~/llama.cpp"),
            paths.expand_home("~/tools/llama.cpp"),
            Path("/opt/llama.cpp"),
        ]
        for base in candidates:
            if (base / "convert_hf_to_gguf.py").exists():
                return base
        return None

    def llama_cpp_convert_script(self) -> Path | None:
        root = self.llama_cpp_root()
        if root is None:
            return None
        candidate = root / "convert_hf_to_gguf.py"
        return candidate if candidate.exists() else None

    def llama_quantize_bin(self) -> Path | None:
        root = self.llama_cpp_root()
        if root is None:
            return None
        for rel in ("build/bin/llama-quantize.exe", "build/bin/llama-quantize", "llama-quantize.exe", "llama-quantize"):
            candidate = root / rel
            if candidate.exists():
                return candidate
        return None

    def llama_server_bin(self) -> Path | None:
        import shutil

        env = os.environ.get("OLA_LLM_LLAMA_SERVER")
        if env:
            candidate = paths.expand_home(env)
            if candidate.exists():
                return candidate
        root = self.llama_cpp_root()
        if root is not None:
            for rel in ("build/bin/llama-server.exe", "build/bin/llama-server", "llama-server.exe", "llama-server"):
                candidate = root / rel
                if candidate.exists():
                    return candidate
        found = shutil.which("llama-server")
        return Path(found) if found else None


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
