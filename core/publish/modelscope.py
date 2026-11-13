"""直传 ModelScope（与 huggingface.py 同一套语义：跳过已上传、失败可重试）。"""

from __future__ import annotations

from pathlib import Path
from typing import Callable

ProgressFn = Callable[[dict], None]


def _api(token: str):
    try:
        from modelscope.hub.api import HubApi
    except ImportError as exc:
        raise RuntimeError("缺少 modelscope：pip install modelscope") from exc
    api = HubApi()
    api.login(token)
    return api


def check(repo: str, token: str) -> dict:
    api = _api(token)
    try:
        exists = bool(api.repo_exists(repo_id=repo, repo_type="model", token=token))
    except Exception:  # noqa: BLE001
        exists = False
    return {"exists": exists, "repo": repo}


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
    def notify(event: dict) -> None:
        if progress:
            progress(event)

    def check_stop() -> None:
        if should_stop and should_stop():
            raise RuntimeError("已取消")

    root = Path(root)
    api = _api(token)
    visibility = "private" if private else "public"
    notify({"t": "log", "line": f"[modelscope] 准备仓库 {repo}（{visibility}）"})
    api.create_repo(
        repo,
        token=token,
        visibility=visibility,
        repo_type="model",
        exist_ok=True,
    )

    files = [{"path": "manifest.json", "file": root / "exports" / "manifest.json"}]
    for item in manifest.get("files", []):
        files.append({"path": item["path"], "file": root / item["path"]})

    uploaded, skipped = [], []
    for index, item in enumerate(files, start=1):
        check_stop()
        path = item["file"]
        if not path.exists():
            notify({"t": "warn", "id": "publish.missing", "message": f"跳过缺失文件 {item['path']}"})
            continue
        notify({"t": "log", "line": f"[modelscope] 上传 {item['path']}"})
        try:
            api.upload_file(
                path_or_fileobj=str(path),
                path_in_repo=item["path"],
                repo_id=repo,
                token=token,
                repo_type="model",
                commit_message=f"minimind-studio: {manifest.get('name')}",
            )
            uploaded.append(item["path"])
        except Exception as exc:  # noqa: BLE001 - 单文件失败不终止整包
            notify({"t": "warn", "id": "publish.file", "message": f"{item['path']}: {exc}"})
            skipped.append(item["path"])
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
        "target": "modelscope",
        "repo": repo,
        "url": f"https://www.modelscope.cn/models/{repo}",
        "uploaded": uploaded,
        "skipped": skipped,
    }
