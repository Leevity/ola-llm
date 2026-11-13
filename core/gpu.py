"""环境探测：torch / CUDA / 显存 / 磁盘。结果做短缓存，避免每次请求都 import torch。"""

from __future__ import annotations

import os
import platform
import shutil
import subprocess
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

_CACHE: dict[str, tuple[float, "EnvInfo"]] = {}
_CACHE_TTL = 30.0


@dataclass
class EnvInfo:
    python: str = ""
    torch: str | None = None
    transformers: str | None = None
    cuda: str | None = None
    gpu: str | None = None
    vram_total_mb: int | None = None
    vram_free_mb: int | None = None
    disk_free_gb: float | None = None
    disk_total_gb: float | None = None
    platform: str = ""
    device: str = "cpu"
    extra: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


_PROBE = r"""
import json
out = {}
try:
    import torch
    out["torch"] = torch.__version__
    out["cuda"] = torch.version.cuda
    out["cuda_available"] = bool(torch.cuda.is_available())
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        out["gpu"] = props.name
        out["vram_total_mb"] = int(props.total_memory / (1024 * 1024))
        free, total = torch.cuda.mem_get_info()
        out["vram_free_mb"] = int(free / (1024 * 1024))
except Exception as exc:
    out["torch_error"] = f"{type(exc).__name__}: {exc}"
try:
    import transformers
    out["transformers"] = transformers.__version__
except Exception:
    pass
print(json.dumps(out))
"""


def _probe_torch() -> dict:
    """在子进程里探测，避免把 torch 加载进服务进程（省内存、防 DLL 冲突）。"""
    try:
        proc = subprocess.run(
            [sys.executable, "-c", _PROBE],
            capture_output=True,
            text=True,
            timeout=90,
            encoding="utf-8",
            errors="replace",
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {"torch_error": str(exc)}
    line = (proc.stdout or "").strip().splitlines()
    if not line:
        return {"torch_error": (proc.stderr or "probe failed")[:400]}
    import json

    try:
        return json.loads(line[-1])
    except json.JSONDecodeError:
        return {"torch_error": line[-1][:400]}


def detect(force: bool = False) -> EnvInfo:
    cached = _CACHE.get("env")
    if cached and not force and time.time() - cached[0] < _CACHE_TTL:
        return cached[1]

    info = EnvInfo(
        python=platform.python_version(),
        platform=platform.platform(),
    )
    probe = _probe_torch()
    info.torch = probe.get("torch")
    info.transformers = probe.get("transformers")
    info.cuda = probe.get("cuda")
    info.gpu = probe.get("gpu")
    info.vram_total_mb = probe.get("vram_total_mb")
    info.vram_free_mb = probe.get("vram_free_mb")
    if probe.get("cuda_available"):
        info.device = "cuda"
    if probe.get("torch_error"):
        info.extra["torchError"] = probe["torch_error"]

    drive = os.environ.get("MINIMIND_STUDIO_HOME") or str(Path.home())
    target = Path(drive)
    while not target.exists() and target != target.parent:
        target = target.parent
    try:
        usage = shutil.disk_usage(target)
        info.disk_free_gb = round(usage.free / 1e9, 1)
        info.disk_total_gb = round(usage.total / 1e9, 1)
    except OSError:
        pass

    _CACHE["env"] = (time.time(), info)
    return info


def clear_cache() -> None:
    _CACHE.clear()
