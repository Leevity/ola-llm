"""Model Hub & Trainer REST API (``/api/v1/*``).

为 Ola ``ola-local-model-hub`` 插件提供统一的薄封装接口：
* 健康与硬件探测（复用 :mod:`core.gpu`）；
* 类 Ollama 模型仓库管理（列表 / 异步拉取 / 进度 / 安全删除）；
* 一键 ``llama-server`` 推理启停（强制 ``127.0.0.1`` + 随机端口 + ``--skip-chat-parsing`` + API Key）；
* 微调工坊（建项目 / 体检 / ``hf_peft`` 训练 / 进度 / 三段评测 / 双量化 GGUF 导出并自动注册）。
"""

from __future__ import annotations

import json
import os
import re
import secrets
import shutil
from pathlib import Path
from typing import Any
from urllib.parse import unquote

from fastapi import APIRouter, Request
from pydantic import BaseModel, ConfigDict, Field

from core import __version__, models as models_pkg, paths, runs as runs_pkg, services, tasks as tasks_pkg
from core.check import build_stats
from core.data import read_jsonl
from core.engines import get_engine
from core.engines.convert import export as export_pkg
from core.eval import aggregate, read_raw
from core.gpu import detect as detect_gpu
from core.services import HealthBlocked, ProcessRunner, RunConflict
from core.spec import sha256_file

from ._helpers import fail, ok
from ..jobs import QueueFull
from .tasks import _tokenizer

router = APIRouter(tags=["hub-v1"])

DEFAULT_QUANT_TYPES = ["Q8_0", "Q4_K_M"]
DEFAULT_EXPORT_FORMATS = ["merged", "gguf"]


# --------------------------------------------------------------------------- #
# Pydantic Payloads
# --------------------------------------------------------------------------- #
class PullPayload(BaseModel):
    source: str = Field(default="modelscope", pattern="^(modelscope|hf-mirror|huggingface|url)$")
    model: str | None = None
    repo: str | None = None
    url: str | None = None
    filename: str | None = None
    revision: str = "main"
    name: str | None = None


class ServeStartPayload(BaseModel):
    model_id: str
    host: str | None = None
    port: int | None = Field(default=None, ge=1, le=65535)
    ctx_size: int = Field(default=4096, ge=256, le=131072)
    n_gpu_layers: int = Field(default=-1, ge=-1)
    threads: int | None = Field(default=None, ge=1, le=256)
    api_key: str | None = None


class ProjectCreatePayload(BaseModel):
    project_id: str | None = None
    name: str = ""
    base: str = "Qwen/Qwen2.5-0.5B-Instruct"
    kind: str = Field(default="tool_call_router", pattern="^(tool_call_router|sft_chat|classification)$")
    system_txt: str | None = None
    system: str | None = None
    tools_json: Any = None
    tools: Any = None
    dataset_jsonl: Any = None
    dataset: Any = None
    holdout_jsonl: Any = None
    generalization_jsonl: Any = None
    catalog_md: str | None = None
    checks: dict | None = None


class ProjectCheckPayload(BaseModel):
    max_seq_len: int = Field(default=2900, ge=64, le=32768)
    base: str | None = None


class ProjectTrainPayload(BaseModel):
    base: str | dict | None = None
    hyperparams: dict | None = None
    auto_vram: bool = True
    force: bool = False


class EvaluatePayload(BaseModel):
    re_run: bool = False


class HubExportPayload(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    quant_types: list[str] | str = Field(default_factory=lambda: list(DEFAULT_QUANT_TYPES))
    formats: list[str] = Field(default_factory=lambda: list(DEFAULT_EXPORT_FORMATS))
    auto_register: bool = Field(default=True, alias="register")
    model_name: str | None = None


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def _is_within(path: Path, root: Path) -> bool:
    try:
        resolved = path.resolve()
        resolved_root = root.resolve()
        return resolved != resolved_root and resolved.is_relative_to(resolved_root)
    except (OSError, ValueError):
        return False


def _check_model_id_safe(model_id: str, request: Request) -> str | None:
    raw = request.scope.get("raw_path") or b""
    raw_decoded = unquote(raw.decode("latin-1", errors="ignore"))
    decoded = unquote(model_id)
    for text in (raw_decoded, decoded):
        if "\x00" in text or "\\" in text:
            return "模型 ID 含非法字符"
        if ".." in text.split("/"):
            return "模型 ID 不允许包含路径穿越片段"
    if not decoded or decoded.startswith("/") or re.match(r"^[A-Za-z]:", decoded):
        return "模型 ID 格式非法"
    return None


def _serialize_model(entry: models_pkg.ModelEntry) -> dict:
    resolved = entry.resolved()
    kind = entry.kind or models_pkg.infer_kind(entry.format)
    quant = entry.quant or (models_pkg.detect_quant(resolved.name) if entry.format == "gguf" else None)
    size_bytes = entry.bytes
    if not size_bytes and resolved.exists():
        if resolved.is_file():
            size_bytes = resolved.stat().st_size
        else:
            size_bytes = sum(f.stat().st_size for f in resolved.rglob("*") if f.is_file())
    return {
        "id": entry.id,
        "name": entry.name,
        "kind": kind,
        "format": entry.format,
        "path": str(resolved),
        "size_bytes": size_bytes,
        "quant": quant,
        "sha256": entry.sha256,
        "source": entry.source,
        "repo": entry.repo,
        "revision": entry.revision,
        "exists": entry.exists(),
    }


def _auto_hf_hyperparams(vram_total_mb: int | None) -> dict:
    if vram_total_mb and vram_total_mb >= 16000:
        return {"batch_size": 4, "accumulation_steps": 2, "dtype": "bfloat16"}
    if vram_total_mb and vram_total_mb >= 8000:
        return {"batch_size": 2, "accumulation_steps": 4, "dtype": "bfloat16"}
    return {"batch_size": 1, "accumulation_steps": 8, "dtype": "float16"}


def _parse_tools(raw: Any) -> list[dict]:
    if isinstance(raw, str):
        data = json.loads(raw)
    else:
        data = raw
    if not isinstance(data, list) or not data:
        raise ValueError("tools_json 必须是非空数组")
    for item in data:
        fn = item.get("function") if isinstance(item, dict) else None
        if not fn or not fn.get("name"):
            raise ValueError("tools_json 每项必须是 {type:'function', function:{name,...}}")
    return data


def _parse_jsonl_payload(raw: Any, field_name: str) -> list[dict]:
    rows: list[dict] = []
    if isinstance(raw, list):
        for idx, item in enumerate(raw, 1):
            if not isinstance(item, dict):
                raise ValueError(f"{field_name} 第 {idx} 项必须是对象")
            rows.append(item)
        return rows
    if isinstance(raw, str):
        for lineno, line in enumerate(raw.splitlines(), 1):
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{field_name} 第 {lineno} 行 JSON 解析失败: {exc}") from exc
            if not isinstance(obj, dict):
                raise ValueError(f"{field_name} 第 {lineno} 行必须是对象")
            rows.append(obj)
        return rows
    raise ValueError(f"{field_name} 必须是 JSONL 字符串或对象数组")


def _write_jsonl_lines(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = "\n".join(json.dumps(r, ensure_ascii=False) for r in rows)
    path.write_text((text + "\n") if text else "", encoding="utf-8")


def _tail_lines(path: Path, limit: int = 50) -> list[str]:
    if not path.exists() or limit <= 0:
        return []
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    return lines[-limit:]


def _extract_progress(run_id: str) -> dict:
    run_dir = paths.run_dir(run_id)
    progress: dict[str, Any] = {
        "step": None,
        "total_steps": None,
        "epoch": None,
        "loss": None,
        "lr": None,
        "eta_s": None,
    }
    events_path = run_dir / "events.jsonl"
    if events_path.exists():
        last_step: dict | None = None
        last_epoch: dict | None = None
        for line in events_path.read_text(encoding="utf-8", errors="replace").splitlines():
            if not line.strip():
                continue
            try:
                ev = json.loads(line)
            except json.JSONDecodeError:
                continue
            if ev.get("t") == "step":
                last_step = ev
            elif ev.get("t") == "epoch":
                last_epoch = ev
        if last_step:
            for k in ("step", "total_steps", "epoch", "loss", "lr", "eta_s"):
                if last_step.get(k) is not None:
                    progress[k] = last_step[k]
        elif last_epoch:
            progress["epoch"] = last_epoch.get("epoch")
            progress["loss"] = last_epoch.get("loss")
        return progress

    # fallback：从 console.log 里提取类似 step=10/100 loss=0.42
    log_path = run_dir / "console.log"
    if log_path.exists():
        step_re = re.compile(r"step[=:\s]+(\d+)(?:/(\d+))?", re.IGNORECASE)
        loss_re = re.compile(r"loss[=:\s]+([0-9]+(?:\.[0-9]+)?)", re.IGNORECASE)
        for line in reversed(log_path.read_text(encoding="utf-8", errors="replace").splitlines()[-200:]):
            sm = step_re.search(line)
            lm = loss_re.search(line)
            if sm or lm:
                if sm:
                    progress["step"] = int(sm.group(1))
                    if sm.group(2):
                        progress["total_steps"] = int(sm.group(2))
                if lm:
                    progress["loss"] = float(lm.group(1))
                break
    return progress


def _register_gguf_artifact(spec, src: Path, model_name: str | None = None) -> models_pkg.ModelEntry:
    gguf_dir = paths.models_dir() / "gguf"
    gguf_dir.mkdir(parents=True, exist_ok=True)
    safe_prefix = re.sub(r"[^A-Za-z0-9._-]+", "-", model_name or f"{spec.task_id}-{spec.run_id}").strip("-")
    dst_name = f"{safe_prefix}-{src.name}"
    dst = gguf_dir / dst_name
    if dst.resolve() != src.resolve():
        if dst.exists():
            dst.unlink()
        try:
            os.link(src, dst)
        except OSError:
            shutil.copy2(src, dst)
    entry = models_pkg.add_local(
        dst,
        name=dst.stem,
        linked=False,
        source="export",
        repo=dst.name,
        revision="main",
    )
    return entry


def _top_mistakes(report, limit: int = 10) -> list[dict]:
    items: list[dict] = []
    for seg_name, samples in (
        ("generalization", report.generalization.samples),
        ("holdout", report.holdout.samples),
        ("backtest", report.misclassified),
    ):
        for sample in samples:
            items.append(
                {
                    "segment": seg_name,
                    "text": sample.text,
                    "gt": sample.gt,
                    "pred": sample.pred,
                    "raw": sample.raw,
                }
            )
            if len(items) >= limit:
                return items
    return items


# --------------------------------------------------------------------------- #
# 1. 健康与硬件探测
# --------------------------------------------------------------------------- #
@router.get("/health")
def hub_health(request: Request):
    env = detect_gpu()
    target = paths.home()
    while not target.exists() and target != target.parent:
        target = target.parent
    disk_free_bytes = None
    disk_total_bytes = None
    try:
        usage = shutil.disk_usage(target)
        disk_free_bytes = usage.free
        disk_total_bytes = usage.total
    except OSError:
        pass
    return ok(
        {
            "status": "ok",
            "version": __version__,
            "device": env.device,
            "gpu": env.gpu,
            "cuda": env.cuda,
            "vram_total_mb": env.vram_total_mb,
            "vram_free_mb": env.vram_free_mb,
            "disk_free_gb": env.disk_free_gb,
            "disk_total_gb": env.disk_total_gb,
            "disk_free_bytes": disk_free_bytes,
            "disk_total_bytes": disk_total_bytes,
            "serve": request.app.state.serve.status(),
            "active_run": request.app.state.jobs.active(),
            "models_dir": str(paths.models_dir()),
        }
    )


# --------------------------------------------------------------------------- #
# 2. 类 Ollama 模型仓库管理
# --------------------------------------------------------------------------- #
@router.get("/models")
def hub_list_models(kind: str | None = None, search: str | None = None):
    items = [_serialize_model(entry) for entry in models_pkg.list_models()]
    if kind and kind.strip().lower() in {"base_hf", "gguf"}:
        target_kind = kind.strip().lower()
        items = [item for item in items if item.get("kind") == target_kind]
    if search and search.strip():
        needle = search.strip().lower()
        items = [
            item
            for item in items
            if needle in str(item.get("id", "")).lower()
            or needle in str(item.get("name", "")).lower()
            or needle in str(item.get("repo", "")).lower()
        ]
    return ok({"models": items, "models_dir": str(paths.models_dir())})


@router.post("/models/pull")
def hub_pull_model(payload: PullPayload, request: Request):
    target = payload.model or payload.repo or payload.url
    if not target:
        return fail("BAD_REQUEST", "需要提供 model / repo / url", 400)
    try:
        job = request.app.state.pull_jobs.start(
            source=payload.source,
            model=target,
            revision=payload.revision,
            filename=payload.filename,
            name=payload.name,
        )
    except ValueError as exc:
        return fail("BAD_REQUEST", str(exc), 400)
    return ok(job)


@router.get("/models/pull/{job_id}")
def hub_pull_status(job_id: str, request: Request):
    try:
        paths.safe_id(job_id, "job_id")
    except ValueError as exc:
        return fail("BAD_REQUEST", str(exc), 400)
    job = request.app.state.pull_jobs.get(job_id)
    if job is None:
        return fail("NOT_FOUND", f"下载任务不存在: {job_id}", 404)
    return ok(job)


@router.delete("/models/{model_id:path}")
def hub_delete_model(model_id: str, request: Request, force: bool = False):
    bad = _check_model_id_safe(model_id, request)
    if bad:
        return fail("PATH_TRAVERSAL", bad, 400)

    try:
        entry = models_pkg.get(model_id)
    except KeyError:
        return fail("NOT_FOUND", f"模型不存在: {model_id}", 404)

    resolved = entry.resolved()
    if not _is_within(resolved, paths.models_dir()):
        return fail("PATH_TRAVERSAL", "拒绝删除受控模型目录以外的路径", 403)

    if request.app.state.serve.is_serving_model(model_id):
        return fail("MODEL_IN_USE", f"模型正在推理服务中使用: {model_id}，请先调用 /api/v1/serve/stop", 409)

    try:
        result = models_pkg.delete(model_id, force=force)
    except PermissionError as exc:
        return fail("REFERENCED", str(exc), 409)
    except KeyError as exc:
        return fail("NOT_FOUND", str(exc), 404)
    return ok({"id": model_id, "deleted": True, "removed_bytes": result.get("removedBytes", 0)})


# --------------------------------------------------------------------------- #
# 3. 一键推理服务管理（llama-server）
# --------------------------------------------------------------------------- #
@router.post("/serve/start")
def hub_serve_start(payload: ServeStartPayload, request: Request):
    try:
        entry = models_pkg.get(payload.model_id)
    except KeyError:
        return fail("NOT_FOUND", f"模型不存在: {payload.model_id}", 404)

    if entry.format != "gguf":
        return fail("NOT_GGUF", f"仅支持 GGUF 模型启动推理服务（当前格式: {entry.format}）", 400)

    model_path = entry.resolved()
    if not _is_within(model_path, paths.models_dir()):
        return fail("PATH_TRAVERSAL", "模型路径不在受控模型目录内", 403)
    if not model_path.exists():
        return fail("NOT_FOUND", f"模型文件不存在: {model_path}", 404)

    try:
        state = request.app.state.serve.start(
            model_id=entry.id,
            model_path=model_path.resolve(),
            host=payload.host or "127.0.0.1",
            port=payload.port,
            ctx_size=payload.ctx_size,
            n_gpu_layers=payload.n_gpu_layers,
            threads=payload.threads,
            api_key=payload.api_key,
        )
    except ValueError as exc:
        return fail("BAD_REQUEST", str(exc), 400)
    except FileNotFoundError as exc:
        return fail("LLAMA_SERVER_MISSING", str(exc), 503)
    except RuntimeError as exc:
        return fail("SERVE_FAILED", str(exc), 500)
    return ok(state)


@router.post("/serve/stop")
def hub_serve_stop(request: Request):
    result = request.app.state.serve.stop()
    return ok(result)


# --------------------------------------------------------------------------- #
# 4. 微调工坊接口
# --------------------------------------------------------------------------- #
@router.post("/projects")
def hub_create_project(payload: ProjectCreatePayload):
    pid = (payload.project_id or "").strip()
    if not pid:
        slug = re.sub(r"[^A-Za-z0-9._-]+", "-", payload.name or "").strip("-._")[:32]
        pid = f"{slug}-{secrets.token_hex(3)}" if slug else f"proj-{secrets.token_hex(4)}"
    try:
        paths.safe_id(pid, "project_id")
    except ValueError as exc:
        return fail("BAD_REQUEST", str(exc), 400)

    system_text = payload.system_txt if payload.system_txt is not None else payload.system
    tools_raw = payload.tools_json if payload.tools_json is not None else payload.tools
    dataset_raw = payload.dataset_jsonl if payload.dataset_jsonl is not None else payload.dataset

    if system_text is None:
        return fail("BAD_REQUEST", "system_txt 不能为空", 400)
    if tools_raw is None:
        return fail("BAD_REQUEST", "tools_json 不能为空", 400)
    if dataset_raw is None:
        return fail("BAD_REQUEST", "dataset_jsonl 不能为空", 400)

    try:
        tools = _parse_tools(tools_raw)
        rows = _parse_jsonl_payload(dataset_raw, "dataset_jsonl")
        holdout_rows = (
            _parse_jsonl_payload(payload.holdout_jsonl, "holdout_jsonl")
            if payload.holdout_jsonl is not None
            else None
        )
        gen_rows = (
            _parse_jsonl_payload(payload.generalization_jsonl, "generalization_jsonl")
            if payload.generalization_jsonl is not None
            else None
        )
    except (ValueError, json.JSONDecodeError) as exc:
        return fail("BAD_REQUEST", str(exc), 400)

    task_data: dict[str, Any] = {
        "id": pid,
        "name": payload.name or pid,
        "kind": payload.kind,
        "base": payload.base,
        "files": {
            "system": system_text,
            "tools": tools,
        },
    }
    if payload.catalog_md is not None:
        task_data["files"]["catalog"] = payload.catalog_md
    if payload.checks:
        task_data["checks"] = payload.checks

    try:
        task = tasks_pkg.create(task_data)
    except Exception as exc:  # noqa: BLE001
        return fail("BAD_PROJECT", str(exc), 400)

    folder = task.dir()
    _write_jsonl_lines(folder / "dataset.jsonl", rows)
    if holdout_rows is not None:
        _write_jsonl_lines(folder / "holdout.jsonl", holdout_rows)
    if gen_rows is not None:
        _write_jsonl_lines(folder / "generalization.jsonl", gen_rows)

    return ok(
        {
            "project_id": task.id,
            "task_id": task.id,
            "name": task.name,
            "kind": task.kind,
            "base": task.base,
            "dir": str(folder),
            "dataset_rows": len(rows),
            "tools_count": len(tools),
        }
    )


@router.post("/projects/{project_id}/check")
def hub_check_project(project_id: str, request: Request, payload: ProjectCheckPayload | None = None):
    try:
        paths.safe_id(project_id, "project_id")
    except ValueError as exc:
        return fail("BAD_REQUEST", str(exc), 400)
    try:
        task = tasks_pkg.get(project_id)
    except FileNotFoundError:
        return fail("NOT_FOUND", f"项目不存在: {project_id}", 404)

    dataset_path = task.dir() / "dataset.jsonl"
    if not dataset_path.exists():
        return fail("NOT_FOUND", f"项目缺少 dataset.jsonl: {project_id}", 404)

    body = payload or ProjectCheckPayload()
    base_tokenizer_dir = None
    try:
        tokenizer = _tokenizer(task, request)
        if body.base:
            try:
                entry = models_pkg.get(body.base)
                base_tokenizer_dir = entry.tokenizer_path
            except KeyError:
                pass
    except FileNotFoundError as exc:
        return fail("NO_TOKENIZER", str(exc), 400)

    try:
        rows = read_jsonl(dataset_path)
        report = services.run_health(
            task,
            dataset_path,
            tokenizer,
            body.max_seq_len,
            base_tokenizer_dir=base_tokenizer_dir,
        )
        stats = build_stats(task, rows, tokenizer)
    except Exception as exc:  # noqa: BLE001
        return fail("CHECK_FAILED", f"{type(exc).__name__}: {exc}", 400)

    checks_dump = [c.model_dump(mode="json") for c in report.checks]
    return ok(
        {
            "project_id": project_id,
            "verdict": report.verdict,
            "block": [c for c in checks_dump if c["level"] == "block"],
            "warn": [c for c in checks_dump if c["level"] == "warn"],
            "checks": checks_dump,
            "dataset_rows": report.dataset_rows,
            "tokens_max": report.tokens_max,
            "required_len": report.required_len,
            "suggested_max_seq_len": report.suggested_max_seq_len,
            "stats": stats,
        }
    )


@router.post("/projects/{project_id}/train")
def hub_train_project(project_id: str, request: Request, payload: ProjectTrainPayload | None = None):
    try:
        paths.safe_id(project_id, "project_id")
    except ValueError as exc:
        return fail("BAD_REQUEST", str(exc), 400)
    try:
        task = tasks_pkg.get(project_id)
    except FileNotFoundError:
        return fail("NOT_FOUND", f"项目不存在: {project_id}", 404)

    body = payload or ProjectTrainPayload()
    hp = dict(body.hyperparams or {})
    if body.auto_vram:
        env = detect_gpu()
        defaults = _auto_hf_hyperparams(env.vram_total_mb)
        for key, value in defaults.items():
            hp.setdefault(key, value)

    # 强制使用 hf_peft 引擎
    base_arg: Any = body.base if body.base is not None else task.base
    if isinstance(base_arg, str):
        try:
            entry = models_pkg.get(base_arg)
            base_arg = {
                **entry.to_base_ref().model_dump(),
                "path": str(entry.resolved()),
                "engine": "hf_peft",
            }
        except KeyError:
            base_arg = {"path": base_arg, "format": "transformers", "engine": "hf_peft"}
    elif isinstance(base_arg, dict):
        base_arg = {**base_arg, "engine": "hf_peft"}

    try:
        result = request.app.state.jobs.submit(
            task,
            base=base_arg,
            hyperparams=hp,
            force=body.force,
        )
    except QueueFull as exc:
        return fail("QUEUE_FULL", f"排队已满（{exc.size} 条）", 429)
    except HealthBlocked as exc:
        return fail(
            "HEALTH_BLOCKED",
            "体检验证未通过，未创建 run",
            422,
            {"health": exc.report.model_dump(mode="json")},
        )
    except RunConflict as exc:
        return fail("RUN_CONFLICT", f"已有运行中的 run: {exc.run_id}", 409, {"runId": exc.run_id})
    except FileNotFoundError as exc:
        return fail("NOT_FOUND", str(exc), 404)
    except Exception as exc:  # noqa: BLE001
        return fail("TRAIN_FAILED", f"{type(exc).__name__}: {exc}", 400)

    return ok(
        {
            "run_id": result["runId"],
            "project_id": project_id,
            "status": result["status"],
            "engine": "hf_peft",
            "queued": result.get("queued", False),
            "position": result.get("position"),
            "reused": result.get("reused", False),
            "hyperparams": hp,
        }
    )


@router.get("/runs/{run_id}")
def hub_get_run(run_id: str, tail: int = 50):
    try:
        paths.safe_id(run_id, "run_id")
    except ValueError as exc:
        return fail("BAD_REQUEST", str(exc), 400)
    try:
        spec = runs_pkg.load(run_id)
    except FileNotFoundError:
        return fail("NOT_FOUND", f"run 不存在: {run_id}", 404)

    eval_report = runs_pkg.read_eval(run_id)
    export_status = export_pkg.read_status(spec)
    return ok(
        {
            "run_id": spec.run_id,
            "project_id": spec.task_id,
            "status": spec.status,
            "engine": spec.engine.name,
            "progress": _extract_progress(run_id),
            "eval": (
                {
                    "overall": eval_report.overall,
                    "holdout": eval_report.holdout.model_dump(mode="json"),
                    "generalization": eval_report.generalization.model_dump(mode="json"),
                    "release_gate": eval_report.release_gate.model_dump(mode="json"),
                    "evaluated_segments": eval_report.evaluated_segments,
                }
                if eval_report
                else None
            ),
            "exports": export_status.get("formats", {}),
            "log_tail": _tail_lines(spec.dir() / "console.log", limit=tail),
            "error": spec.error,
            "updated_at": spec.updated_at,
        }
    )


@router.post("/runs/{run_id}/evaluate")
def hub_evaluate_run(run_id: str, request: Request, payload: EvaluatePayload | None = None):
    try:
        paths.safe_id(run_id, "run_id")
    except ValueError as exc:
        return fail("BAD_REQUEST", str(exc), 400)
    try:
        spec = runs_pkg.load(run_id)
        task = tasks_pkg.get(spec.task_id)
    except FileNotFoundError as exc:
        return fail("NOT_FOUND", str(exc), 404)

    body = payload or EvaluatePayload()
    report = None if body.re_run else runs_pkg.read_eval(run_id)
    if report is None:
        raw_path = spec.dir() / "eval_raw.jsonl"
        if body.re_run or not raw_path.exists():
            engine = get_engine(spec.engine.name)
            cmd = engine.eval_cmd(spec, request.app.state.config)
            result = ProcessRunner().run(
                cmd.argv,
                cwd=cmd.cwd,
                env={**os.environ, **cmd.env},
                timeout=getattr(request.app.state.config, "eval_timeout_s", 3600.0),
            )
            if result.code != 0 or result.error is not None:
                message = (result.error or {}).get("message") or f"评测子进程退出码 {result.code}"
                return fail("EVAL_FAILED", message, 500)
        raw = read_raw(raw_path)
        backtest = [r for r in raw if r.get("kind") == "backtest"]
        general = [r for r in raw if r.get("kind") == "generalization"]
        holdout = [r for r in raw if r.get("kind") == "holdout"]
        report = aggregate(backtest, spec, task, general, holdout)
        runs_pkg.write_eval(run_id, report)

    return ok(
        {
            "run_id": run_id,
            "metrics": {
                "overall": report.overall,
                "holdout": {
                    "total": report.holdout.total,
                    "correct": report.holdout.correct,
                    "accuracy": report.holdout.accuracy,
                },
                "generalization": {
                    "total": report.generalization.total,
                    "correct": report.generalization.correct,
                    "accuracy": report.generalization.accuracy,
                },
                "splits": report.splits,
                "evaluated_segments": report.evaluated_segments,
            },
            "gate": report.gate.model_dump(mode="json"),
            "holdout_gate": report.holdout_gate.model_dump(mode="json"),
            "release_gate": report.release_gate.model_dump(mode="json"),
            "gate_passed": report.release_gate.passed,
            "top_mistakes": _top_mistakes(report, limit=10),
        }
    )


@router.post("/runs/{run_id}/export")
def hub_export_run(run_id: str, request: Request, payload: HubExportPayload | None = None):
    try:
        paths.safe_id(run_id, "run_id")
    except ValueError as exc:
        return fail("BAD_REQUEST", str(exc), 400)
    try:
        spec = runs_pkg.load(run_id)
    except FileNotFoundError:
        return fail("NOT_FOUND", f"run 不存在: {run_id}", 404)
    if spec.status != "done":
        return fail("RUN_NOT_DONE", f"run 尚未完成（{spec.status}），无法导出", 409)

    body = payload or HubExportPayload()
    if isinstance(body.quant_types, str):
        quant_types = [q.strip().upper() for q in body.quant_types.split(",") if q.strip()]
    else:
        quant_types = [q.strip().upper() for q in body.quant_types if q.strip()]
    if not quant_types:
        quant_types = list(DEFAULT_QUANT_TYPES)

    formats = [f for f in body.formats if f in export_pkg.FORMATS]
    if not formats:
        return fail("BAD_REQUEST", f"formats 必须包含 {list(export_pkg.FORMATS)} 之一", 400)

    config = request.app.state.config
    result = export_pkg.run_export(spec, config, formats, quant_types=quant_types)
    if result.get("returncode", 1) != 0 or result.get("error") is not None:
        err = result.get("error") or {}
        message = err.get("message") if isinstance(err, dict) else str(err)
        return fail("EXPORT_FAILED", message or f"导出失败（exit={result.get('returncode')}）", 500)

    gguf_dir = spec.dir() / "exports" / "gguf"
    gguf_files = sorted(gguf_dir.glob("*.gguf")) if gguf_dir.exists() else []
    files_out: list[dict] = []
    registered: list[dict] = []
    for fpath in gguf_files:
        info = {
            "name": fpath.name,
            "path": str(fpath),
            "quant": models_pkg.detect_quant(fpath.name),
            "size_bytes": fpath.stat().st_size,
            "sha256": sha256_file(fpath),
            "model_id": None,
        }
        if body.auto_register:
            entry = _register_gguf_artifact(spec, fpath, model_name=body.model_name)
            info["model_id"] = entry.id
            registered.append(_serialize_model(entry))
        files_out.append(info)

    return ok(
        {
            "run_id": run_id,
            "formats": formats,
            "quant_types": quant_types,
            "files": files_out,
            "registered_models": registered,
            "status": result.get("status", {}),
        }
    )
