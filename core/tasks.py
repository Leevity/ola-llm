"""任务 CRUD 与文件布局。"""

from __future__ import annotations

from pathlib import Path

import yaml
from pydantic import ValidationError

from . import paths
from .build import writer
from .spec import TaskSpec, dump_yaml, load_yaml, sha256_text


def list_tasks() -> list[dict]:
    root = paths.tasks_dir()
    root.mkdir(parents=True, exist_ok=True)
    out: list[dict] = []
    for path in sorted(root.glob("*.yaml")):
        try:
            task = TaskSpec.load(path.stem)
        except Exception as exc:  # noqa: BLE001
            out.append({"id": path.stem, "invalid": True, "error": str(exc)})
            continue
        out.append(summary(task))
    return out


def summary(task: TaskSpec) -> dict:
    dataset = writer.dataset_summary(task)
    review_path = task.dir() / "review" / "queue.jsonl"
    pending = 0
    if review_path.exists():
        import json

        for line in review_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                if json.loads(line).get("status") == "pending":
                    pending += 1
            except json.JSONDecodeError:
                continue
    return {
        "id": task.id,
        "name": task.name or task.id,
        "kind": task.kind,
        "base": task.base,
        "version": task.version,
        "generationMode": task.generation.mode,
        "datasetRows": dataset.get("rows", 0),
        "dataset": dataset,
        "pendingReview": pending,
        "tools": len(task.tool_names()) if task.exists_tools() else 0,
        "checks": task.checks.model_dump(mode="json"),
        "updatedAt": _mtime(task),
    }


def _mtime(task: TaskSpec) -> str | None:
    path = paths.task_yaml(task.id)
    if not path.exists():
        return None
    from datetime import datetime

    return datetime.fromtimestamp(path.stat().st_mtime).astimezone().isoformat(timespec="seconds")


def get(task_id: str) -> TaskSpec:
    return TaskSpec.load(task_id)


def yaml_text(task: TaskSpec) -> str:
    return yaml.safe_dump(
        task.model_dump(mode="json"), allow_unicode=True, sort_keys=False, width=120
    )


def create(payload: dict | str) -> TaskSpec:
    """从 dict 或任务 yaml 文本创建；同时落 ``system.txt`` / ``tools.json`` / ``catalog.md``。"""
    data = _as_dict(payload)
    task = TaskSpec.model_validate(data)
    _ensure_files(task, data)
    task.save()
    return task


def update(task_id: str, payload: dict | str) -> TaskSpec:
    data = _as_dict(payload)
    data["id"] = task_id
    task = TaskSpec.model_validate(data)
    _ensure_files(task, data)
    task.save()
    return task


def _as_dict(payload: dict | str) -> dict:
    if isinstance(payload, dict):
        return dict(payload)
    try:
        data = yaml.safe_load(payload)
    except yaml.YAMLError as exc:
        raise ValueError(f"YAML 解析失败: {exc}") from exc
    if not isinstance(data, dict):
        raise ValueError("任务 yaml 必须是对象")
    return data


def _ensure_files(task: TaskSpec, raw: dict) -> None:
    """若上传了内联内容，写到任务目录；否则从内置模板兜底复制。"""
    folder = task.dir()
    folder.mkdir(parents=True, exist_ok=True)
    inline = raw.get("files") if isinstance(raw.get("files"), dict) else {}

    system_prompt = inline.get("system") or raw.get("systemPrompt")
    if system_prompt:
        (folder / task.system_prompt_file).write_text(system_prompt.strip() + "\n", encoding="utf-8")
    elif not (folder / task.system_prompt_file).exists():
        src = paths.TEMPLATES_DIR / "tool-call-router" / "system.txt"
        if src.exists():
            (folder / task.system_prompt_file).write_text(src.read_text(encoding="utf-8"), encoding="utf-8")

    tools = inline.get("tools") or raw.get("tools")
    if tools:
        import json

        text = tools if isinstance(tools, str) else json.dumps(tools, ensure_ascii=False, indent=2)
        (folder / task.tools_file).write_text(text, encoding="utf-8")
    elif not (folder / task.tools_file).exists():
        src = paths.TEMPLATES_DIR / "tool-call-router" / "tools.json"
        if src.exists():
            (folder / task.tools_file).write_text(src.read_text(encoding="utf-8"), encoding="utf-8")

    catalog = inline.get("catalog")
    if catalog and task.catalog_file:
        (folder / task.catalog_file).write_text(catalog, encoding="utf-8")


def delete(task_id: str) -> dict:
    from .runs import list_runs

    used = [r.run_id for r in list_runs(task_id=task_id)]
    if used:
        raise PermissionError(f"该任务下仍有 {len(used)} 个 run: {used[:3]}")
    folder = paths.task_dir(task_id)
    yaml_path = paths.task_yaml(task_id)
    import shutil

    size = 0
    for target in (folder,):
        if target.exists():
            size += sum(f.stat().st_size for f in target.rglob("*") if f.is_file())
            shutil.rmtree(target, ignore_errors=True)
    if yaml_path.exists():
        size += yaml_path.stat().st_size
        yaml_path.unlink()
    return {"id": task_id, "removedBytes": size}


def contract_hash(task: TaskSpec) -> str:
    parts = [
        task.system_prompt() if task.exists_system_prompt() else "",
        task.tools_sha256() if task.exists_tools() else "",
        task.catalog_text() or "",
        task.kind,
    ]
    return sha256_text("|".join(parts))
