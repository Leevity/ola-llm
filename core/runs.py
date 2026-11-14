"""run 目录生命周期与状态机。

一个 run 目录就是一次训练的全部真相：``run.yaml`` 记录配置与指纹，其余文件都是产物。
``index.sqlite`` 只是投影，删掉可重建。
"""

from __future__ import annotations

import json
import os
import secrets
import shutil
from datetime import datetime
from pathlib import Path

from . import paths
from .spec import (
    BaseRef,
    DatasetRef,
    EngineRef,
    EnvInfo,
    EvalParams,
    EvalReport,
    HealthReport,
    HyperParams,
    RunSpec,
    RunStatus,
    TaskSpec,
    dump_yaml,
    now_iso,
    sha256_file,
)

LEGAL_TRANSITIONS: dict[str, set[str]] = {
    "queued": {"preparing", "cancelled", "failed"},
    "preparing": {"training", "failed", "cancelled"},
    "training": {"evaluating", "failed", "cancelled"},
    "evaluating": {"done", "failed", "cancelled"},
    "done": {"queued"},
    "failed": {"queued"},
    "cancelled": {"queued"},
}

ACTIVE_STATUSES = {"queued", "preparing", "training", "evaluating"}

# 心跳：监督进程（服务 / CLI）在子进程运行期间定期 touch 该文件。
# 没有它就只能靠「状态是不是活动态」猜活，进程被关窗口后 run 会永久卡在 training。
HEARTBEAT_FILE = "heartbeat"
HEARTBEAT_STALE_S = 180.0


def new_run_id() -> str:
    return datetime.now().strftime("%Y%m%d-%H%M") + "-" + secrets.token_hex(2)


def create(
    task: TaskSpec,
    base: BaseRef,
    hyperparams: HyperParams,
    *,
    engine: str,
    fingerprint: str = "",
    eval_params: EvalParams | None = None,
    env: EnvInfo | None = None,
    dataset_source: Path | None = None,
    run_id: str | None = None,
) -> RunSpec:
    dataset_path = dataset_source or (task.dir() / "dataset.jsonl")
    if not dataset_path.exists():
        raise FileNotFoundError(f"缺少数据集: {dataset_path}")
    rows = _count_rows(dataset_path)
    if rows < 2:
        raise ValueError("数据集少于 2 条，无法训练")

    rid = run_id or new_run_id()
    target = paths.run_dir(rid)
    if target.exists():
        raise FileExistsError(f"run 已存在: {rid}")
    target.mkdir(parents=True)

    stored = target / "dataset.jsonl"
    shutil.copyfile(dataset_path, stored)

    spec = RunSpec(
        run_id=rid,
        task_id=task.id,
        status="queued",
        fingerprint=fingerprint,
        base=base,
        engine=EngineRef(name=engine),
        dataset=DatasetRef(file="dataset.jsonl", sha256=sha256_file(stored), rows=rows),
        hyperparams=hyperparams,
        eval=eval_params or EvalParams(),
        env=env or EnvInfo(),
    )
    spec.save()
    (target / "console.log").touch()
    return spec


def _count_rows(path: Path) -> int:
    with open(path, "r", encoding="utf-8") as fh:
        return sum(1 for line in fh if line.strip())


def load(run_id: str) -> RunSpec:
    return RunSpec.load(run_id)


def save(spec: RunSpec) -> None:
    spec.save()


def set_status(spec: RunSpec, status: RunStatus, **extra) -> RunSpec:
    allowed = LEGAL_TRANSITIONS.get(spec.status, set())
    if spec.status != status and status not in allowed:
        raise ValueError(f"非法状态转移: {spec.status} → {status}")
    spec.status = status
    if status in ("done", "failed", "cancelled"):
        spec.updated_at = now_iso()
    for key, value in extra.items():
        setattr(spec, key, value)
    spec.save()
    return spec


def list_runs(task_id: str | None = None, status: str | None = None) -> list[RunSpec]:
    root = paths.runs_dir()
    if not root.exists():
        return []
    specs: list[RunSpec] = []
    for child in root.iterdir():
        if not child.is_dir() or not (child / "run.yaml").exists():
            continue
        try:
            spec = RunSpec.load(child.name)
        except Exception:  # noqa: BLE001 - 坏目录不应让列表整体失败
            continue
        if task_id and spec.task_id != task_id:
            continue
        if status and spec.status != status:
            continue
        specs.append(spec)
    specs.sort(key=lambda s: s.created_at, reverse=True)
    return specs


def find_reusable(fingerprint: str) -> RunSpec | None:
    if not fingerprint:
        return None
    for spec in list_runs():
        if spec.fingerprint == fingerprint and spec.status == "done":
            return spec
    return None


def active_run() -> RunSpec | None:
    for spec in list_runs():
        if spec.status in ACTIVE_STATUSES:
            return spec
    return None


def mark_interrupted(
    message: str = "宿主进程已消失（无 supervisor 收尾），可续训",
    *,
    only_stale: bool = False,
) -> list[str]:
    """把手头「活动态但已无人推进」的 run 标成 ``failed(INTERRUPTED)``。

    正常路径由 :meth:`server.jobs.JobManager.recover` 在服务启动时兜底；但
    ``core.engines.*`` 被 CLI / 验收脚本直接拉起时没有服务实例——进程被关窗口 /
    kill 掉后，run.yaml 会永远停在 ``training``，于是 ``active_run()`` 永久非空，
    新的 run 全部撞 RunConflict。返回被收尾的 run_id。

    ``only_stale=True`` 时只处理心跳过期的 run（见 :func:`heartbeat_age`），
    用于「可能还有别的进程在正常跑」的场景，避免误杀。
    """
    cleaned: list[str] = []
    for spec in list_runs():
        if spec.status not in {"preparing", "training", "evaluating"}:
            continue
        if only_stale and not is_stale(spec):
            continue
        spec.status = "failed"
        spec.error = {"code": "INTERRUPTED", "message": message}
        spec.save()
        append_log(spec.run_id, f"[reconcile] {message}")
        cleaned.append(spec.run_id)
    return cleaned


def heartbeat_path(run_id: str) -> Path:
    return paths.run_dir(run_id) / HEARTBEAT_FILE


def touch_heartbeat(run_id: str) -> None:
    """监督进程每隔几秒调一次。任何异常都吞掉——心跳不能影响训练本身。"""
    try:
        path = heartbeat_path(run_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(str(int(datetime.now().timestamp())), encoding="utf-8")
    except OSError:
        pass


def heartbeat_age(run_id: str) -> float | None:
    """心跳文件距今多少秒；文件不存在返回 ``None``。"""
    path = heartbeat_path(run_id)
    try:
        return max(0.0, datetime.now().timestamp() - path.stat().st_mtime)
    except OSError:
        return None


def is_stale(spec: RunSpec, limit_s: float = HEARTBEAT_STALE_S) -> bool:
    """活动态的 run 是否已经没人推进。

    有心跳就看心跳；没有心跳（旧版本创建的 run，或还没进到子进程阶段）就看
    ``updated_at``——建 run 时写过一次，长时间停在活动态且没心跳同样算死。
    """
    age = heartbeat_age(spec.run_id)
    if age is not None:
        return age > limit_s
    try:
        updated = datetime.fromisoformat(spec.updated_at)
    except (TypeError, ValueError):
        return True
    return (datetime.now(updated.tzinfo) - updated).total_seconds() > limit_s


def delete(run_id: str) -> dict:
    spec = load(run_id)
    if spec.status in {"preparing", "training", "evaluating"}:
        raise PermissionError("运行中的 run 不能删除，请先取消")
    folder = spec.dir()
    size = sum(f.stat().st_size for f in folder.rglob("*") if f.is_file()) if folder.exists() else 0
    shutil.rmtree(folder, ignore_errors=True)
    return {"runId": run_id, "removedBytes": size}


def read_health(run_id: str) -> HealthReport | None:
    path = paths.run_dir(run_id) / "health.json"
    if not path.exists():
        return None
    return HealthReport.model_validate(json.loads(path.read_text(encoding="utf-8")))


def write_health(run_id: str, report: HealthReport) -> Path:
    path = paths.run_dir(run_id) / "health.json"
    path.write_text(json.dumps(report.model_dump(mode="json"), ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def read_eval(run_id: str) -> EvalReport | None:
    path = paths.run_dir(run_id) / "eval.json"
    if not path.exists():
        return None
    return EvalReport.model_validate(json.loads(path.read_text(encoding="utf-8")))


def write_eval(run_id: str, report: EvalReport) -> Path:
    path = paths.run_dir(run_id) / "eval.json"
    path.write_text(json.dumps(report.model_dump(mode="json"), ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def artifacts(run_id: str) -> list[dict]:
    folder = paths.run_dir(run_id)
    names = [
        ("lora.pth", "LoRA 权重"),
        ("adapter_model.safetensors", "LoRA adapter"),
        ("merged", "合并模型目录"),
        ("gguf", "GGUF 目录"),
        ("ollama/Modelfile", "Ollama Modelfile"),
        ("eval.json", "评测报告"),
        ("health.json", "体检报告"),
        ("console.log", "控制台日志"),
    ]
    out = []
    for name, label in names:
        path = folder / name
        if not path.exists():
            continue
        size = path.stat().st_size if path.is_file() else sum(f.stat().st_size for f in path.rglob("*") if f.is_file())
        out.append({"path": name, "label": label, "bytes": size, "isDir": path.is_dir()})
    for child in sorted((folder / "exports").glob("*")) if (folder / "exports").exists() else []:
        size = child.stat().st_size if child.is_file() else sum(f.stat().st_size for f in child.rglob("*") if f.is_file())
        out.append({"path": f"exports/{child.name}", "label": "导出", "bytes": size, "isDir": child.is_dir()})
    return out


def append_log(run_id: str, line: str) -> None:
    path = paths.run_dir(run_id) / "console.log"
    with open(path, "a", encoding="utf-8") as fh:
        fh.write(line.rstrip("\n") + "\n")


def read_log(run_id: str, offset: int = 0, limit: int = 200_000) -> dict:
    path = paths.run_dir(run_id) / "console.log"
    if not path.exists():
        return {"offset": 0, "text": "", "size": 0}
    size = path.stat().st_size
    offset = max(0, min(offset, size))
    with open(path, "rb") as fh:
        fh.seek(offset)
        data = fh.read(limit)
    return {
        "offset": offset + len(data),
        "text": data.decode("utf-8", errors="replace"),
        "size": size,
    }


def write_yaml_file(path: Path, payload: dict) -> Path:
    dump_yaml(payload, path)
    return path
