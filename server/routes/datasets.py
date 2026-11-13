"""数据集路由：给一份 jsonl 就能体检 / 反推 catalog，不要求先建任务。"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from fastapi import APIRouter, Request
from pydantic import BaseModel

from core import paths
from core.build.template import catalog_from_jsonl
from core.check import build_stats, run_checks
from core.data import read_jsonl
from core.spec import TaskSpec
from core.tokens import TokenizerAdapter

from ._helpers import fail, ok

router = APIRouter(tags=["datasets"])


class CheckPayload(BaseModel):
    path: str
    taskId: str | None = None
    maxSeqLen: int = 2900


class CatalogPayload(BaseModel):
    path: str
    limitPerIntent: int = 24


@router.post("/datasets/check")
def check_dataset(payload: CheckPayload, request: Request):
    from .tasks import _tokenizer

    path = Path(payload.path)
    if not path.exists():
        return fail("NOT_FOUND", f"文件不存在: {path}", 404)
    try:
        rows = read_jsonl(path)
        if payload.taskId:
            from core import tasks as tasks_pkg

            task = tasks_pkg.get(payload.taskId)
        else:
            task = _ephemeral_task(path, rows)
        tokenizer = _tokenizer(task, request)
        report = run_checks(task, rows, tokenizer, payload.maxSeqLen, dataset_path=path)
        stats = build_stats(task, rows, tokenizer)
    except Exception as exc:  # noqa: BLE001
        return fail("CHECK_FAILED", f"{type(exc).__name__}: {exc}", 400)
    return ok({**report.model_dump(mode="json"), "stats": stats})


@router.post("/datasets/catalog")
def catalog(payload: CatalogPayload):
    path = Path(payload.path)
    if not path.exists():
        return fail("NOT_FOUND", f"文件不存在: {path}", 404)
    return ok({"catalog": catalog_from_jsonl(path, payload.limitPerIntent)})


@router.get("/datasets/tokenizer")
def tokenizer_info(request: Request):
    config = request.app.state.config
    path = config.minimind_model_dir
    if not (path / "tokenizer.json").exists():
        return fail("NO_TOKENIZER", f"找不到 tokenizer: {path}", 404)
    adapter = TokenizerAdapter.from_dir(path)
    return ok(
        {
            "source": str(path),
            "fingerprint": adapter.fingerprint,
            "vocabSize": len(adapter.tk),
            "bosTokenId": adapter.tk.bos_token_id,
            "eosTokenId": adapter.tk.eos_token_id,
            "bosId": adapter.bos_id,
            "eosId": adapter.eos_id,
        }
    )


def _ephemeral_task(path: Path, rows: list[dict]) -> TaskSpec:
    """不写 yaml 的临时任务：把数据里的 system/tools 落到 ``tasks/_adhoc-<hash>/``。"""
    system = next((m for m in rows[0]["conversations"] if m.get("role") == "system"), {})
    tools = system.get("tools")
    if isinstance(tools, str):
        tools = json.loads(tools)
    if not isinstance(tools, list) or not tools:
        raise ValueError("数据里没有 tools，无法做路由体检（可用 taskId 指定任务）")

    digest = hashlib.sha256(path.read_bytes()).hexdigest()[:8]
    task_id = f"adhoc-{digest}"  # 必须以字母数字开头（paths.safe_id 不允许前导下划线）
    folder = paths.task_dir(task_id)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "system.txt").write_text(system.get("content", "") + "\n", encoding="utf-8")
    (folder / "tools.json").write_text(json.dumps(tools, ensure_ascii=False, indent=2), encoding="utf-8")
    return TaskSpec(id=task_id, name=f"临时：{path.stem}", base="minimind-3")
