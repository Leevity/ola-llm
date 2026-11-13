"""直传 Hugging Face。

token 只以环境变量名传入，调用方负责读出；这里不落日志、不回显。
已存在的仓库复用（``exist_ok=True``），已上传且大小一致的文件跳过，便于中断后重试。
"""

from __future__ import annotations

from pathlib import Path
from typing import Callable

ProgressFn = Callable[[dict], None]


def _remote_sizes(api, repo: str, token: str) -> dict[str, int]:
    sizes: dict[str, int] = {}
    try:
        for item in api.list_repo_tree(repo_id=repo, recursive=True, token=token):
            size = getattr(item, "size", None)
            path = getattr(item, "path", None)
            if path and size is not None:
                sizes[path] = int(size)
    except Exception:  # noqa: BLE001 - 空仓库/权限问题都不影响上传
        return {}
    return sizes


def check(repo: str, token: str) -> dict:
    try:
        from huggingface_hub import HfApi
    except ImportError as exc:
        raise RuntimeError("缺少 huggingface_hub：pip install huggingface_hub") from exc
    api = HfApi(token=token)
    try:
        info = api.repo_info(repo_id=repo, token=token)
    except Exception:  # noqa: BLE001
        return {"exists": False, "repo": repo}
    return {"exists": True, "repo": repo, "private": bool(getattr(info, "private", False))}


def upload(
    manifest: dict,
    root: str | Path,
    repo: str,
    token: str,
    *,
    private: bool = True,
    progress: ProgressFn | None = None,
    should_stop: Callable[[], bool] | None = None,
) -> dict:
    from huggingface_hub import HfApi

    def notify(event: dict) -> None:
        if progress:
            progress(event)

    def check_stop() -> None:
        # 每传完一个文件检查一次：取消不该等整包传完
        if should_stop and should_stop():
            raise RuntimeError("已取消")

    root = Path(root)
    api = HfApi(token=token)
    notify({"t": "log", "line": f"[hf] 准备仓库 {repo}"})
    api.create_repo(repo_id=repo, repo_type="model", private=private, exist_ok=True, token=token)

    remote = _remote_sizes(api, repo, token)
    files = [{"path": "manifest.json", "file": root / "exports" / "manifest.json", "bytes": 0}]
    for item in manifest.get("files", []):
        files.append({"path": item["path"], "file": root / item["path"], "bytes": item.get("bytes", 0)})

    uploaded, skipped = [], []
    for index, item in enumerate(files, start=1):
        check_stop()
        path = item["file"]
        if not path.exists():
            notify({"t": "warn", "id": "publish.missing", "message": f"跳过缺失文件 {item['path']}"})
            continue
        size = path.stat().st_size
        if remote.get(item["path"]) == size:
            skipped.append(item["path"])
            notify({"t": "log", "line": f"[hf] 已存在，跳过 {item['path']}"})
        else:
            notify({"t": "log", "line": f"[hf] 上传 {item['path']}（{size} bytes）"})
            api.upload_file(
                path_or_fileobj=str(path),
                path_in_repo=item["path"],
                repo_id=repo,
                repo_type="model",
                token=token,
                commit_message=f"minimind-studio: {manifest.get('name')}",
            )
            uploaded.append(item["path"])
        notify(
            {
                "t": "eval_step",
                "step": index,
                "total_steps": len(files),
                "eta_s": 0,
                "message": item["path"],
            }
        )

    return {
        "target": "huggingface",
        "repo": repo,
        "url": f"https://huggingface.co/{repo}",
        "uploaded": uploaded,
        "skipped": skipped,
    }
