"""HOME 解析、目录布局与跨平台路径工具。

数据目录默认 ``%USERPROFILE%\\.minimind-studio``，可用 ``MINIMIND_STUDIO_HOME`` 覆盖；
仓库内的 ``templates/`` 与 ``web/dist`` 属于代码目录，独立于 HOME。
"""

from __future__ import annotations

import os
import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
TEMPLATES_DIR = REPO_ROOT / "templates"
WEB_DIST = REPO_ROOT / "web" / "dist"

_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")


def home() -> Path:
    """数据根目录，每次调用都重新读取环境变量（测试会临时改写）。"""
    env = os.environ.get("MINIMIND_STUDIO_HOME")
    root = Path(env).expanduser() if env else Path.home() / ".minimind-studio"
    return root.resolve()


def models_dir() -> Path:
    return home() / "models"


def tasks_dir() -> Path:
    return home() / "tasks"


def runs_dir() -> Path:
    return home() / "runs"


def exports_dir() -> Path:
    return home() / "exports"


def dist_dir() -> Path:
    return home() / "dist"


def config_path() -> Path:
    return home() / "config.yaml"


def index_path() -> Path:
    return home() / "index.sqlite"


def ensure_layout() -> None:
    for d in (home(), models_dir(), tasks_dir(), runs_dir(), exports_dir(), dist_dir()):
        d.mkdir(parents=True, exist_ok=True)


def safe_id(value: str, what: str = "id") -> str:
    """校验 id 只含安全字符，挡住 ``../`` 之类的路径穿越。"""
    if not _ID_RE.match(value or ""):
        raise ValueError(f"非法{what}: {value!r}")
    return value


def task_dir(task_id: str) -> Path:
    return tasks_dir() / safe_id(task_id, "task id")


def task_yaml(task_id: str) -> Path:
    return tasks_dir() / f"{safe_id(task_id, 'task id')}.yaml"


def run_dir(run_id: str) -> Path:
    return runs_dir() / safe_id(run_id, "run id")


def model_dir(source: str, repo: str, revision: str) -> Path:
    # repo 形如 ``jingyaogong/minimind-3``，拆成两级目录
    parts = [safe_id(p, "repo segment") for p in repo.replace("\\", "/").split("/") if p]
    if not parts:
        raise ValueError(f"非法 repo: {repo!r}")
    return models_dir() / safe_id(source, "source") / Path(*parts) / safe_id(revision, "revision")


def rel_to_home(path: Path | str) -> str:
    """把绝对路径压成 ``~`` 形式，写进 yaml 时便于迁移。"""
    p = Path(path)
    try:
        return "~/" + p.resolve().relative_to(home()).as_posix()
    except ValueError:
        return str(p)


def expand_home(value: str | Path) -> Path:
    text = str(value)
    if text.startswith("~/"):
        return home() / text[2:]
    return Path(text).expanduser()
