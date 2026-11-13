"""模型库：列底座、导入本地目录、下载、转换、删除（带引用检查）。"""

from __future__ import annotations

from pathlib import Path

from fastapi import APIRouter, Request
from pydantic import BaseModel, Field

from core import models as models_pkg
from core import paths
from core import runs as runs_pkg
from core.services import ProcessRunner

from ._helpers import fail, ok

router = APIRouter(tags=["models"])

CONVERT_TIMEOUT_S = 900.0


class ImportPayload(BaseModel):
    path: str
    name: str | None = None
    linked: bool = True
    source: str = "local"
    repo: str | None = None


class DownloadPayload(BaseModel):
    source: str = Field(pattern="^(hf|modelscope)$")
    repo: str
    revision: str = "main"


class ConvertPayload(BaseModel):
    name: str | None = None


def _serialize(entry: models_pkg.ModelEntry, refs: list[str]) -> dict:
    return {
        **entry.__dict__,
        "exists": entry.exists(),
        "referencedBy": refs,
        "sizeMb": round(entry.bytes / 1e6, 1) if entry.bytes else 0,
    }


@router.get("/models")
def list_models():
    items = []
    for entry in models_pkg.list_models():
        try:
            refs = models_pkg.references(entry.id)
        except KeyError:
            refs = []
        items.append(_serialize(entry, refs))
    return ok({"models": items, "home": str(models_pkg.paths.models_dir())})


@router.post("/models/import")
def import_model(payload: ImportPayload):
    try:
        entry = models_pkg.add_local(
            payload.path,
            name=payload.name,
            linked=payload.linked,
            source=payload.source,
            repo=payload.repo,
        )
    except Exception as exc:  # noqa: BLE001
        return fail("IMPORT_FAILED", str(exc), 400)
    return ok(_serialize(entry, []))


@router.post("/models/download")
def download_model(payload: DownloadPayload):
    try:
        entry = models_pkg.download(payload.source, payload.repo, payload.revision)
    except Exception as exc:  # noqa: BLE001
        return fail("DOWNLOAD_FAILED", f"{type(exc).__name__}: {exc}", 400)
    return ok(_serialize(entry, []))


@router.delete("/models/{model_id:path}")
def delete_model(model_id: str, force: bool = False):
    try:
        result = models_pkg.delete(model_id, force=force)
    except PermissionError as exc:
        return fail("REFERENCED", str(exc), 409)
    except KeyError as exc:
        return fail("NOT_FOUND", str(exc), 404)
    return ok(result)


@router.post("/models/{model_id:path}/convert")
def convert_model(model_id: str, request: Request, payload: ConvertPayload | None = None):
    """transformers 目录 → minimind 原生 ``.pth``（子进程里跑，避免服务进程吃显存）。"""
    try:
        entry = models_pkg.get(model_id)
    except KeyError as exc:
        return fail("NOT_FOUND", str(exc), 404)
    if entry.format != "transformers":
        return fail("ALREADY_NATIVE", "该底座已是原生 .pth", 400)

    config = request.app.state.config
    # 产物写进 HOME，不往上游 minimind 仓库里丢文件
    target = paths.home() / "exports" / "native" / f"{entry.name}_native.pth"
    argv = [
        config.python_exe(),
        "-m",
        "core.engines.convert.native_runner",
        "--source",
        str(entry.resolved()),
        "--target",
        str(target),
        "--hidden-size",
        str(entry.hidden_size or 768),
        "--layers",
        str(entry.num_hidden_layers or 8),
    ]
    if entry.use_moe:
        argv.append("--use-moe")

    result = ProcessRunner().run(argv, cwd=paths.REPO_ROOT, timeout=CONVERT_TIMEOUT_S)
    if result.cancelled:
        return fail("CONVERT_CANCELLED", "转换已取消", 409)
    if result.code != 0 or result.error is not None:
        tail = " | ".join(result.stderr_tail[-5:])
        message = (result.error or {}).get("message") or f"转换子进程退出码 {result.code}: {tail[:600]}"
        return fail("CONVERT_FAILED", message, 500)

    payload_result = next((e for e in reversed(result.events) if e.get("t") == "result"), None)
    if payload_result is None or not Path(payload_result.get("path", "")).exists():
        return fail("CONVERT_FAILED", "转换没有产出 .pth 文件", 500)

    native = models_pkg.add_local(
        payload_result["path"],
        name=f"{entry.name}-native",
        linked=True,
        source=entry.source,
        repo=f"{entry.repo}-native",
    )
    converted = {k: v for k, v in payload_result.items() if k != "t"}
    return ok({**_serialize(native, []), "convert": converted})
