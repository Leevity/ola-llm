"""Model Hub 管理器：异步模型拉取队列 + ``llama-server`` 推理子进程生命周期。

设计原则：
* 只做轻量调度与状态跟踪，模型注册/校验复用 :mod:`core.models`；
* 下载任务记录落盘 ``HOME/models/pull_jobs.json``，服务重启后可查历史状态；
* ``llama-server`` 强制绑定 ``127.0.0.1``、随机空闲端口、随机 API Key 与 ``--skip-chat-parsing``。
"""

from __future__ import annotations

import json
import os
import secrets
import signal
import socket
import subprocess
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Callable
from urllib.parse import unquote, urlparse

from core import models as models_pkg
from core import paths
from core.config import StudioConfig
from core.spec import now_iso

HF_MIRROR_ENDPOINT = "https://hf-mirror.com"
ALLOWED_PULL_SOURCES = ("modelscope", "hf-mirror", "huggingface", "url")
_CHUNK_SIZE = 1024 * 1024


def _jobs_path() -> Path:
    return paths.models_dir() / "pull_jobs.json"


def _load_jobs() -> dict[str, dict]:
    path = _jobs_path()
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, dict) and isinstance(data.get("jobs"), dict):
            return data["jobs"]
    except (OSError, json.JSONDecodeError):
        pass
    return {}


def _save_jobs(jobs: dict[str, dict]) -> None:
    path = _jobs_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps({"jobs": jobs}, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def _free_port(host: str = "127.0.0.1") -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind((host, 0))
        return int(sock.getsockname()[1])


def _safe_filename(name: str) -> str:
    raw = unquote(name).strip()
    if not raw or "/" in raw or "\\" in raw or "\x00" in raw or raw in {".", ".."} or ".." in raw:
        raise ValueError(f"非法文件名: {name!r}")
    return raw


def _validate_repo(repo: str) -> list[str]:
    if not repo or "\x00" in repo or "\\" in repo:
        raise ValueError(f"非法 repo: {repo!r}")
    parts = [p for p in repo.split("/") if p]
    if not parts:
        raise ValueError(f"非法 repo: {repo!r}")
    for part in parts:
        paths.safe_id(part, "repo segment")
    return parts


def download_from_repo(
    source: str,
    repo: str,
    *,
    revision: str = "main",
    filename: str | None = None,
    target_dir: Path,
    on_progress: Callable[[dict], None] | None = None,
) -> Path:
    """从 modelscope / hf-mirror / huggingface 下载目录或单个 .gguf 文件。"""
    target_dir.mkdir(parents=True, exist_ok=True)
    if filename:
        safe_file = _safe_filename(filename)
        if source == "modelscope":
            from modelscope.hub.file_download import model_file_download

            downloaded = model_file_download(
                model_id=repo,
                file_path=safe_file,
                revision=revision,
                local_dir=str(target_dir),
            )
            return Path(downloaded)
        from huggingface_hub import hf_hub_download

        kwargs: dict[str, Any] = {
            "repo_id": repo,
            "filename": safe_file,
            "revision": revision,
            "local_dir": str(target_dir),
        }
        if source == "hf-mirror":
            kwargs["endpoint"] = HF_MIRROR_ENDPOINT
        downloaded = hf_hub_download(**kwargs)
        return Path(downloaded)

    if source == "modelscope":
        from modelscope import snapshot_download as ms_download

        ms_download(repo, revision=revision, local_dir=str(target_dir))
        return target_dir

    from huggingface_hub import snapshot_download

    kwargs = {
        "repo_id": repo,
        "revision": revision,
        "local_dir": str(target_dir),
        "ignore_patterns": ["*.git*", "*.md"],
    }
    if source == "hf-mirror":
        kwargs["endpoint"] = HF_MIRROR_ENDPOINT
    snapshot_download(**kwargs)
    return target_dir


def download_from_url(
    url: str,
    target_file: Path,
    *,
    on_progress: Callable[[dict], None] | None = None,
) -> Path:
    """支持 Range 断点续传的直链流式下载（默认用于单文件 .gguf）。"""
    parsed = urlparse(url)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise ValueError(f"非法下载 URL: {url!r}")

    target_file.parent.mkdir(parents=True, exist_ok=True)
    part_file = target_file.with_suffix(target_file.suffix + ".part")
    existing = part_file.stat().st_size if part_file.exists() else 0

    headers: dict[str, str] = {"User-Agent": "ola-llm-hub/1.0"}
    if existing > 0:
        headers["Range"] = f"bytes={existing}-"

    req = urllib.request.Request(url, headers=headers)
    started = time.monotonic()
    downloaded = existing
    total_bytes: int | None = None

    with urllib.request.urlopen(req, timeout=60) as resp:
        status = getattr(resp, "status", 200)
        if status == 206:
            content_range = resp.headers.get("Content-Range", "")
            if "/" in content_range:
                tail = content_range.rsplit("/", 1)[-1].strip()
                if tail.isdigit():
                    total_bytes = int(tail)
            mode = "ab"
        else:
            downloaded = 0
            cl = resp.headers.get("Content-Length")
            if cl and cl.isdigit():
                total_bytes = int(cl)
            mode = "wb"

        with open(part_file, mode) as fh:
            while True:
                chunk = resp.read(_CHUNK_SIZE)
                if not chunk:
                    break
                fh.write(chunk)
                downloaded += len(chunk)
                elapsed = max(time.monotonic() - started, 1e-3)
                progress = round(downloaded / total_bytes, 4) if total_bytes else None
                if on_progress:
                    on_progress(
                        {
                            "downloaded_bytes": downloaded,
                            "total_bytes": total_bytes,
                            "progress": progress,
                            "speed_bps": int(downloaded / elapsed),
                        }
                    )

    part_file.replace(target_file)
    return target_file


class PullJobManager:
    """异步拉取模型作业管理（内存锁 + JSON 落盘）。"""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._jobs: dict[str, dict] = {}
        self._loaded_home: str | None = None

    def _ensure_loaded(self) -> None:
        current_home = str(paths.home())
        if self._loaded_home != current_home:
            self._jobs = _load_jobs()
            self._loaded_home = current_home

    def _persist(self) -> None:
        _save_jobs(self._jobs)

    def get(self, job_id: str) -> dict | None:
        with self._lock:
            self._ensure_loaded()
            job = self._jobs.get(job_id)
            return dict(job) if job is not None else None

    def list(self) -> list[dict]:
        with self._lock:
            self._ensure_loaded()
            items = [dict(j) for j in self._jobs.values()]
        items.sort(key=lambda j: j.get("created_at", ""), reverse=True)
        return items

    def _update(self, job_id: str, **fields: Any) -> None:
        with self._lock:
            self._ensure_loaded()
            job = self._jobs.get(job_id)
            if job is None:
                return
            job.update(fields)
            job["updated_at"] = now_iso()
            self._persist()

    def start(
        self,
        *,
        source: str,
        model: str,
        revision: str = "main",
        filename: str | None = None,
        name: str | None = None,
    ) -> dict:
        if source not in ALLOWED_PULL_SOURCES:
            raise ValueError(f"不支持的 source: {source}，可选: {', '.join(ALLOWED_PULL_SOURCES)}")
        model = (model or "").strip()
        if not model:
            raise ValueError("model 不能为空")

        if source == "url":
            parsed = urlparse(model)
            if parsed.scheme not in {"http", "https"} or not parsed.netloc:
                raise ValueError(f"非法下载 URL: {model!r}")
            raw_name = filename or Path(unquote(parsed.path)).name
            safe_file = _safe_filename(raw_name)
            target_dir = paths.models_dir() / "gguf"
            target_path = target_dir / safe_file
            repo_key = safe_file
            display_name = name or Path(safe_file).stem
        else:
            _validate_repo(model)
            safe_rev = paths.safe_id(revision, "revision")
            if filename:
                safe_file = _safe_filename(filename)
                target_dir = paths.model_dir(source, model, safe_rev)
                target_path = target_dir / safe_file
                repo_key = f"{model}/{safe_file}"
                display_name = name or Path(safe_file).stem
            else:
                safe_file = None
                target_dir = paths.model_dir(source, model, safe_rev)
                target_path = target_dir
                repo_key = model
                display_name = name or model.split("/")[-1]

        job_id = f"pull-{secrets.token_hex(6)}"
        now = now_iso()
        job = {
            "job_id": job_id,
            "status": "queued",
            "source": source,
            "model": model,
            "filename": safe_file,
            "revision": revision,
            "progress": 0.0,
            "downloaded_bytes": 0,
            "total_bytes": None,
            "speed_bps": 0,
            "model_id": None,
            "path": str(target_path),
            "error": None,
            "created_at": now,
            "updated_at": now,
        }
        with self._lock:
            self._ensure_loaded()
            self._jobs[job_id] = job
            self._persist()

        home_env = str(paths.home())

        def worker() -> None:
            self._update(job_id, status="running")

            def on_progress(info: dict) -> None:
                self._update(job_id, **{k: v for k, v in info.items() if v is not None})

            try:
                if source == "url":
                    result_path = download_from_url(model, target_path, on_progress=on_progress)
                else:
                    result_path = download_from_repo(
                        source,
                        model,
                        revision=revision,
                        filename=safe_file,
                        target_dir=target_dir,
                        on_progress=on_progress,
                    )
                entry = models_pkg.add_local(
                    result_path,
                    name=display_name,
                    linked=False,
                    source=source,
                    repo=repo_key.replace("/", "_") if source == "url" else repo_key,
                    revision=revision,
                )
                self._update(
                    job_id,
                    status="done",
                    progress=1.0,
                    downloaded_bytes=entry.bytes,
                    total_bytes=entry.bytes,
                    model_id=entry.id,
                    path=str(entry.resolved()),
                    error=None,
                )
            except Exception as exc:  # noqa: BLE001
                self._update(job_id, status="failed", error=f"{type(exc).__name__}: {exc}")

        thread = threading.Thread(target=worker, name=job_id, daemon=True)
        thread.start()
        return dict(job)


SERVE_READY_TIMEOUT_S = 15.0
SERVE_READY_POLL_INTERVAL_S = 0.1
SERVE_HEALTH_REQUEST_TIMEOUT_S = 2.0


def _probe_serve_health(host: str, port: int, api_key: str) -> bool:
    """Return True only when ``llama-server`` reports HTTP 200 on ``/health``."""
    probe_host = "127.0.0.1" if host in {"0.0.0.0", "::", ""} else host
    if ":" in probe_host and not probe_host.startswith("["):
        probe_host = f"[{probe_host}]"
    url = f"http://{probe_host}:{port}/health"
    request = urllib.request.Request(url, headers={"Authorization": f"Bearer {api_key}"})
    try:
        with urllib.request.urlopen(request, timeout=SERVE_HEALTH_REQUEST_TIMEOUT_S) as response:
            return int(getattr(response, "status", 0) or 0) == 200
    except urllib.error.HTTPError:
        return False
    except (urllib.error.URLError, OSError, TimeoutError):
        return False


def _wait_serve_ready(
    proc: subprocess.Popen,
    *,
    host: str,
    port: int,
    api_key: str,
    timeout: float = SERVE_READY_TIMEOUT_S,
    poll_interval: float = SERVE_READY_POLL_INTERVAL_S,
) -> None:
    """Block until the freshly spawned server answers ``/health`` with 200.

    Raises ``RuntimeError`` if the process exits early and ``TimeoutError`` when readiness
    is not reached before ``timeout``.
    """
    deadline = time.monotonic() + max(0.0, timeout)
    while True:
        if proc.poll() is not None:
            raise RuntimeError(f"llama-server 启动后立即退出（exit={proc.returncode}）")
        if _probe_serve_health(host, port, api_key):
            return
        if time.monotonic() >= deadline:
            raise TimeoutError(f"llama-server 在 {timeout:.1f}s 内未就绪（/health 未返回 200）")
        time.sleep(poll_interval)


class ServeManager:
    """管理本机 ``llama-server`` 推理子进程（单实例）。"""

    def __init__(self, config: StudioConfig) -> None:
        self.config = config
        self._lock = threading.Lock()
        self._proc: subprocess.Popen | None = None
        self._state: dict[str, Any] = self._empty_state()

    @staticmethod
    def _empty_state() -> dict[str, Any]:
        return {
            "running": False,
            "model_id": None,
            "model_path": None,
            "host": None,
            "port": None,
            "endpoint": None,
            "pid": None,
            "started_at": None,
        }

    def status(self) -> dict[str, Any]:
        with self._lock:
            proc = self._proc
            if proc is not None and proc.poll() is not None:
                self._proc = None
                self._state = self._empty_state()
            return dict(self._state)

    def is_serving_model(self, model_id: str) -> bool:
        st = self.status()
        return bool(st.get("running") and st.get("model_id") == model_id)

    def start(
        self,
        *,
        model_id: str,
        model_path: Path,
        host: str = "127.0.0.1",
        port: int | None = None,
        ctx_size: int = 4096,
        n_gpu_layers: int = -1,
        threads: int | None = None,
        api_key: str | None = None,
    ) -> dict[str, Any]:
        binary = self.config.llama_server_bin()
        if binary is None:
            raise FileNotFoundError(
                "未找到 llama-server：请运行 python tools/setup_llama_cpp.py "
                "或配置 config.yaml 的 llama_cpp_dir / 环境变量 OLA_LLM_LLAMA_SERVER"
            )

        bind_host = (host or "127.0.0.1").strip()
        if not bind_host or bind_host.startswith("-") or any(ch.isspace() for ch in bind_host):
            raise ValueError(f"非法监听地址 host: {host!r}")
        if port is not None and (not isinstance(port, int) or port <= 0 or port > 65535):
            raise ValueError(f"非法端口 port: {port!r}")

        # 若已有实例先优雅停掉，确保单实例不抢显存
        self.stop()

        listen_port = port if port is not None else _free_port(bind_host)
        key = api_key or secrets.token_urlsafe(24)
        argv = [
            str(binary),
            "-m",
            str(model_path),
            "--host",
            bind_host,
            "--port",
            str(listen_port),
            "--api-key",
            key,
            "--ctx-size",
            str(ctx_size),
            "-ngl",
            str(n_gpu_layers),
            "--skip-chat-parsing",
        ]
        # 意图路由模型用与训练一致的模板（去除空 parameters 的 tools 渲染）
        router_template = (
            paths.REPO_ROOT / "templates" / "tool-call-router" / "qwen-chat-template.jinja"
        )
        if router_template.exists():
            argv.extend(["--jinja", "--chat-template-file", str(router_template)])
        if threads is not None and threads > 0:
            argv.extend(["-t", str(threads)])

        kwargs: dict[str, Any] = {}
        if os.name == "nt":
            kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP  # type: ignore[attr-defined]
        else:
            kwargs["start_new_session"] = True

        proc = subprocess.Popen(
            argv,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            **kwargs,
        )
        try:
            _wait_serve_ready(
                proc,
                host=bind_host,
                port=listen_port,
                api_key=key,
            )
        except Exception:
            if proc.poll() is None:
                try:
                    if os.name == "nt":
                        proc.terminate()
                    else:
                        os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
                    proc.wait(timeout=5)
                except (OSError, subprocess.SubprocessError):
                    try:
                        proc.kill()
                    except OSError:
                        pass
            raise

        started_at = now_iso()
        state = {
            "running": True,
            "model_id": model_id,
            "model_path": str(model_path),
            "host": bind_host,
            "port": listen_port,
            "endpoint": f"http://{bind_host}:{listen_port}/v1",
            "api_key": key,
            "pid": proc.pid,
            "args": argv,
            "started_at": started_at,
        }
        with self._lock:
            self._proc = proc
            self._state = {
                k: v for k, v in state.items() if k != "api_key"
            }
        return state

    def stop(self) -> dict[str, Any]:
        with self._lock:
            proc = self._proc
            prev_model = self._state.get("model_id")
            self._proc = None
            self._state = self._empty_state()

        if proc is None:
            return {"running": False, "stopped": False, "previous_model_id": None}

        if proc.poll() is None:
            try:
                if os.name == "nt":
                    proc.terminate()
                else:
                    os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
                proc.wait(timeout=5)
            except (OSError, subprocess.SubprocessError):
                try:
                    if os.name == "nt":
                        proc.kill()
                    else:
                        os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
                except OSError:
                    pass
                try:
                    proc.wait(timeout=2)
                except (OSError, subprocess.SubprocessError):
                    pass

        return {"running": False, "stopped": True, "previous_model_id": prev_model}
