"""任务与数据集路由：CRUD / analyze / generate / review / build。"""

from __future__ import annotations

import json
from pathlib import Path

from fastapi import APIRouter, Request
from pydantic import BaseModel

from core import build as build_pkg
from core import models as models_pkg
from core import paths
from core import services, tasks as tasks_pkg
from core.analyze import analyze_rows, analyze_source
from core.build import review as review_pkg
from core.data import read_jsonl
from core.tokens import TokenizerAdapter

from ._helpers import fail, ok

router = APIRouter(tags=["tasks"])


class TaskPayload(BaseModel):
    yaml: str | None = None
    task: dict | None = None


class AnalyzePayload(BaseModel):
    source: str | None = None
    taskId: str | None = None


class GeneratePayload(BaseModel):
    mode: str = "template"
    perIntent: int | None = None
    seed: int = 42


class ReviewPayload(BaseModel):
    accept: list[str] = []
    reject: list[str] = []
    edits: list[dict] = []


class BuildPayload(BaseModel):
    source: str = "template"
    path: str | None = None
    maxSeqLen: int = 2900


def _tokenizer(task: tasks_pkg.TaskSpec | None = None, request: Request | None = None) -> TokenizerAdapter:
    config = request.app.state.config if request else None
    adapter: TokenizerAdapter | None = None
    if task is not None:
        try:
            entry = models_pkg.get(task.base)
            if entry.tokenizer_path and Path(entry.tokenizer_path).exists():
                adapter = TokenizerAdapter.from_dir(entry.tokenizer_path)
        except (KeyError, FileNotFoundError):
            adapter = None
    if adapter is None:
        if config is None:
            from core.config import load

            config = load()
        adapter = TokenizerAdapter.from_dir(config.minimind_model_dir)
    # chat.template 显式覆盖：体检与训练必须用同一套渲染
    if task is not None:
        adapter.set_chat_template(task.chat_template_override())
    return adapter


# --------------------------------------------------------------------------- #
@router.get("/tasks")
def list_tasks():
    return ok({"tasks": tasks_pkg.list_tasks()})


@router.post("/tasks")
def create_task(payload: TaskPayload):
    try:
        task = tasks_pkg.create(payload.yaml or payload.task or {})
    except Exception as exc:  # noqa: BLE001
        return fail("BAD_TASK", str(exc), 422)
    return ok({**_summary(task), "yaml": tasks_pkg.yaml_text(task)})


@router.get("/tasks/{task_id}")
def get_task(task_id: str, request: Request):
    try:
        task = tasks_pkg.get(task_id)
    except FileNotFoundError as exc:
        return fail("NOT_FOUND", str(exc), 404)
    dataset = build_pkg.writer.dataset_summary(task)
    return ok(
        {
            **_summary(task),
            "yaml": tasks_pkg.yaml_text(task),
            "systemPrompt": task.read_text(task.system_prompt_file),
            "tools": task.tools() if task.exists_tools() else [],
            "catalog": task.catalog_text(),
            "dataset": dataset,
            "build": build_pkg.read_build_report(task),
            "review": review_pkg.queue_stats(task),
            "health": _read_task_health(task),
            "evaluation": {
                "holdout": build_pkg.split.HOLDOUT_FILE
                if build_pkg.split.holdout_path(task).exists()
                else None,
                "holdoutRows": len(build_pkg.split.read_holdout(task)),
                "generalization": build_pkg.generalize.generalization_summary(task),
            },
        }
    )


def _summary(task: tasks_pkg.TaskSpec) -> dict:
    return tasks_pkg.summary(task)


def _read_task_health(task: tasks_pkg.TaskSpec) -> dict | None:
    path = task.dir() / "health.json"
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


@router.put("/tasks/{task_id}")
def update_task(task_id: str, payload: TaskPayload, request: Request):
    try:
        task = tasks_pkg.update(task_id, payload.yaml or payload.task or {})
    except Exception as exc:  # noqa: BLE001
        return fail("BAD_TASK", str(exc), 422)
    return ok({**_summary(task), "yaml": tasks_pkg.yaml_text(task)})


@router.delete("/tasks/{task_id}")
def delete_task(task_id: str):
    try:
        result = tasks_pkg.delete(task_id)
    except PermissionError as exc:
        return fail("REFERENCED", str(exc), 409)
    return ok(result)


# --------------------------------------------------------------------------- #
@router.post("/analyze")
def analyze(payload: AnalyzePayload, request: Request):
    try:
        if payload.taskId:
            task = tasks_pkg.get(payload.taskId)
            rows = review_pkg.dataset_rows(task)
            tokenizer = _tokenizer(task, request) if rows else None
            return ok(analyze_rows(rows, tokenizer))
        if not payload.source:
            return fail("BAD_REQUEST", "需要 source 或 taskId", 400)
        return ok(analyze_source(payload.source))
    except Exception as exc:  # noqa: BLE001
        return fail("ANALYZE_FAILED", str(exc), 400)


@router.post("/tasks/{task_id}/generate")
async def generate(task_id: str, payload: GeneratePayload, request: Request):
    try:
        task = tasks_pkg.get(task_id)
        tokenizer = _tokenizer(task, request)
        if payload.mode == "llm":
            result = await build_pkg.build_from_llm(
                task, tokenizer, per_intent=payload.perIntent, seed=payload.seed
            )
        elif payload.mode == "both":
            template = build_pkg.build_from_template(task, tokenizer, seed=payload.seed)
            llm = await build_pkg.build_from_llm(
                task, tokenizer, per_intent=payload.perIntent, seed=payload.seed
            )
            result = {"template": template, "llm": llm}
        else:
            result = build_pkg.build_from_template(task, tokenizer, seed=payload.seed)
    except Exception as exc:  # noqa: BLE001
        return fail("GENERATE_FAILED", f"{type(exc).__name__}: {exc}", 400)
    return ok(result)


@router.get("/tasks/{task_id}/review")
def get_review(task_id: str, status: str = "pending", intent: str | None = None, offset: int = 0, limit: int = 50):
    try:
        task = tasks_pkg.get(task_id)
    except FileNotFoundError as exc:
        return fail("NOT_FOUND", str(exc), 404)
    items = review_pkg.load_queue(task)
    if status != "all":
        items = [i for i in items if i.status == status]
    if intent:
        items = [i for i in items if i.intent == intent]
    total = len(items)
    page = [
        {
            "id": i.id,
            "source": i.source,
            "status": i.status,
            "text": i.text,
            "intent": i.intent,
            "arguments": i.arguments,
            "note": i.note,
            "createdAt": i.created_at,
        }
        for i in items[offset : offset + limit]
    ]
    return ok({"total": total, "offset": offset, "limit": limit, "items": page, "stats": review_pkg.queue_stats(task)})


@router.post("/tasks/{task_id}/review")
def decide_review(task_id: str, payload: ReviewPayload):
    try:
        task = tasks_pkg.get(task_id)
        result = review_pkg.apply_decisions(task, payload.accept, payload.reject, payload.edits)
    except Exception as exc:  # noqa: BLE001
        return fail("REVIEW_FAILED", str(exc), 400)
    return ok(result)


@router.post("/tasks/{task_id}/build")
def build_task(task_id: str, payload: BuildPayload, request: Request):
    try:
        task = tasks_pkg.get(task_id)
        tokenizer = _tokenizer(task, request)
        if payload.source == "jsonl":
            if not payload.path:
                return fail("BAD_REQUEST", "source=jsonl 时 path 必填", 400)
            result = build_pkg.import_jsonl(task, Path(payload.path), tokenizer)
        elif payload.source == "template":
            result = build_pkg.build_from_template(task, tokenizer)
        else:
            return fail("BAD_REQUEST", f"未知 source: {payload.source}", 400)

        rows = read_jsonl(task.dir() / "dataset.jsonl")
        report = services.run_health(task, task.dir() / "dataset.jsonl", tokenizer, payload.maxSeqLen)
        result["health"] = report.model_dump(mode="json")
        result["rows"] = len(rows)
    except Exception as exc:  # noqa: BLE001
        return fail("BUILD_FAILED", f"{type(exc).__name__}: {exc}", 400)
    return ok(result)


@router.post("/tasks/{task_id}/catalog/rebuild")
def rebuild_catalog(task_id: str, limitPerIntent: int = 24):
    try:
        task = tasks_pkg.get(task_id)
        path = build_pkg.rebuild_catalog_from_dataset(task, limitPerIntent)
    except Exception as exc:  # noqa: BLE001
        return fail("CATALOG_FAILED", str(exc), 400)
    return ok({"path": str(path), "catalog": path.read_text(encoding="utf-8")})


@router.get("/tasks/{task_id}/schema")
def task_schema(task_id: str):
    """从数据反推工具参数 schema —— 只展示，不写回 tools.json。"""
    from core.build.template import parse_catalog
    from core.schema import build_schema, derive_schema, describe, summary

    try:
        task = tasks_pkg.get(task_id)
    except FileNotFoundError as exc:
        return fail("NOT_FOUND", str(exc), 404)
    if not task.exists_tools():
        return fail("NO_TOOLS", "任务没有 tools.json", 422)
    rows = review_pkg.dataset_rows(task)
    derived = derive_schema(task.tools(), rows)
    catalog_text = task.catalog_text() or ""
    declared = {i.name: i.params for i in parse_catalog(catalog_text) if i.params}
    return ok(
        {
            "tools": [
                {
                    "name": name,
                    "hasParameters": entry["hasParameters"],
                    "samples": entry["samples"],
                    "keys": entry["keys"],
                    "required": entry["required"],
                    "properties": entry["properties"],
                    "conflicts": entry["conflicts"],
                    "schema": build_schema(name, derived) if entry["properties"] else None,
                    "catalogParams": declared.get(name, []),
                }
                for name, entry in sorted(derived.items())
            ],
            "summary": summary(derived),
            "fragment": describe(derived, only_missing=True),
            "rows": len(rows),
        }
    )


@router.get("/tasks/{task_id}/dataset")
def task_dataset(task_id: str, offset: int = 0, limit: int = 50):
    try:
        task = tasks_pkg.get(task_id)
    except FileNotFoundError as exc:
        return fail("NOT_FOUND", str(exc), 404)
    rows = review_pkg.dataset_rows(task)
    return ok(
        {
            "total": len(rows),
            "offset": offset,
            "rows": rows[offset : offset + limit],
            "summary": build_pkg.writer.dataset_summary(task),
        }
    )
