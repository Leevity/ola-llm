"""流水线编排：prepare → probe → train → eval → done。

CLI 与服务共用这一份实现；区别只在于事件往哪里发（stdout / SSE）。
服务端把 :meth:`RunPipeline.execute` 放到线程里跑，取消时杀进程树。
"""

from __future__ import annotations

import json
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from . import paths, runs, tasks as tasks_pkg
from . import contract
from .check import run_checks
from .config import StudioConfig, load as load_config
from .data import read_jsonl, target_call
from .engines import get_engine, resolve_engine_name
from .eval import aggregate, read_raw
from .fingerprints import matches, run_fingerprint
from .spec import (
    BaseRef,
    DatasetRef,
    EvalParams,
    HealthReport,
    HyperParams,
    RunSpec,
    TaskSpec,
    effective_lora_alpha,
    now_iso,
    sha256_file,
)
from .tokens import TokenizerAdapter

EventFn = Callable[[dict], None]
LogFn = Callable[[str], None]

_SECRET_RE = re.compile(r"\b(?:hf_|sk-|ghp_|gho_|github_pat_)[A-Za-z0-9_\-]{16,}\b")


def redact(text: str) -> str:
    """日志脱敏：token 一旦进入 events.jsonl / console.log 就等于泄漏。"""
    if not text:
        return text
    for value in (
        os.environ.get("MINIMIND_STUDIO_TOKEN"),
        os.environ.get("HF_TOKEN"),
        os.environ.get("MODELSCOPE_API_TOKEN"),
    ):
        if value and len(value) >= 8:
            text = text.replace(value, "***")
    return _SECRET_RE.sub("***", text)


def redact_event(event: dict) -> dict:
    """对事件里可能带密钥的文本字段就地脱敏。"""
    for key in ("message", "line", "detail"):
        value = event.get(key)
        if isinstance(value, str):
            event[key] = redact(value)
    return event


class HealthBlocked(Exception):
    def __init__(self, report: HealthReport):
        super().__init__(f"体检验证未通过（{report.verdict}）")
        self.report = report


class RunConflict(Exception):
    def __init__(self, run_id: str):
        super().__init__(f"已有运行中的 run: {run_id}")
        self.run_id = run_id


# --------------------------------------------------------------------------- #
# 子进程执行
# --------------------------------------------------------------------------- #
@dataclass
class ProcessResult:
    code: int = 0
    events: list[dict] = field(default_factory=list)
    stderr_tail: list[str] = field(default_factory=list)
    error: dict | None = None
    probe: dict | None = None
    cancelled: bool = False


class ProcessRunner:
    """跑一个子进程，逐行解析 stdout 的 JSON 事件，stderr 当作日志。"""

    def __init__(self) -> None:
        self.proc: subprocess.Popen | None = None
        self.cancelled = False
        self.timed_out = False
        self._lock = threading.Lock()

    def _terminate(self) -> None:
        """杀掉整棵进程树；不改变 cancelled（超时不算用户取消）。"""
        with self._lock:
            proc = self.proc
        if proc is None or proc.poll() is not None:
            return
        try:
            if os.name == "nt":
                subprocess.run(
                    ["taskkill", "/PID", str(proc.pid), "/T", "/F"],
                    capture_output=True,
                    timeout=20,
                )
            else:
                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        except (OSError, subprocess.SubprocessError):
            try:
                proc.kill()
            except OSError:
                pass

    def cancel(self) -> None:
        with self._lock:
            self.cancelled = True
        self._terminate()

    def run(
        self,
        argv: list[str],
        *,
        cwd: str | Path | None = None,
        env: dict[str, str] | None = None,
        on_event: EventFn | None = None,
        on_log: LogFn | None = None,
        timeout: float | None = None,
    ) -> ProcessResult:
        result = ProcessResult()
        self.timed_out = False
        creationflags = 0
        kwargs: dict = {}
        if os.name == "nt":
            creationflags = subprocess.CREATE_NEW_PROCESS_GROUP  # type: ignore[attr-defined]
        else:
            kwargs["start_new_session"] = True

        proc = subprocess.Popen(
            argv,
            cwd=str(cwd) if cwd else None,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
            creationflags=creationflags,
            **kwargs,
        )
        with self._lock:
            self.proc = proc

        def pump_stdout() -> None:
            assert proc.stdout is not None
            for line in proc.stdout:
                line = line.rstrip("\n")
                if not line:
                    continue
                try:
                    event = json.loads(line)
                except json.JSONDecodeError:
                    if on_log:
                        on_log(redact(line))
                    continue
                if isinstance(event, dict):
                    redact_event(event)
                result.events.append(event)
                kind = event.get("t")
                if kind == "error":
                    result.error = event
                elif kind == "probe":
                    result.probe = event
                if on_event:
                    on_event(event)

        def pump_stderr() -> None:
            assert proc.stderr is not None
            for line in proc.stderr:
                line = redact(line.rstrip("\r\n"))
                if not line:
                    continue
                result.stderr_tail.append(line)
                if len(result.stderr_tail) > 400:
                    result.stderr_tail.pop(0)
                if on_log:
                    on_log(line)

        threads = [
            threading.Thread(target=pump_stdout, daemon=True),
            threading.Thread(target=pump_stderr, daemon=True),
        ]
        for thread in threads:
            thread.start()

        started = time.time()
        try:
            while proc.poll() is None:
                if timeout and time.time() - started > timeout:
                    self.timed_out = True
                    self._terminate()
                    break
                time.sleep(0.2)
        finally:
            for thread in threads:
                thread.join(timeout=5)
            result.code = proc.wait()
            with self._lock:
                self.proc = None

        result.cancelled = self.cancelled
        return result


# --------------------------------------------------------------------------- #
# 准备
# --------------------------------------------------------------------------- #
def resolve_base(
    task: TaskSpec,
    *,
    base: dict | str | None,
    config: StudioConfig,
    tokenizer_dir: str | Path | None = None,
) -> BaseRef:
    """把 ``base``（模型库 id / 路径 / None）解析成 BaseRef。"""
    from . import models

    if isinstance(base, str):
        try:
            return models.get(base).to_base_ref()
        except KeyError:
            base = {"path": base}

    if isinstance(base, dict) and base.get("path"):
        path = paths.expand_home(base["path"])
        fmt = base.get("format") or ("minimind_pth" if path.suffix == ".pth" else "transformers")
        if base.get("sha256"):
            sha = base["sha256"]
        elif path.is_dir():
            sha, _ = models.hash_weights(path)
        else:
            sha = sha256_file(path)
        return BaseRef(
            name=base.get("name") or path.stem,
            path=str(path),
            sha256=sha,
            format=fmt,
            hidden_size=base.get("hidden_size", 768 if fmt == "minimind_pth" else None),
            num_hidden_layers=base.get("num_hidden_layers", 8 if fmt == "minimind_pth" else None),
            use_moe=bool(base.get("use_moe", False)),
            tokenizer_path=base.get("tokenizer_path") or str(tokenizer_dir or config.minimind_model_dir),
            params_m=base.get("params_m"),
        )

    # 未指定：优先进口过的 minimind .pth，其次 HF 目录，最后用仓库默认权重
    # 未指定：优先进口过的 minimind .pth，其次仓库默认权重，再找已登记/同级的 HF 目录
    for entry in models.list_models():
        if entry.format == "minimind_pth" and entry.exists():
            return entry.to_base_ref()
    default_pth = config.minimind_out_dir / "full_sft_768.pth"
    if default_pth.exists():
        return BaseRef(
            name="full_sft_768",
            path=str(default_pth),
            sha256=sha256_file(default_pth),
            format="minimind_pth",
            hidden_size=768,
            num_hidden_layers=8,
            tokenizer_path=str(tokenizer_dir or config.minimind_model_dir),
        )
    for entry in models.list_models():
        if entry.format == "transformers" and entry.exists():
            return entry.to_base_ref()
    for candidate in (
        paths.REPO_ROOT.parent / "models" / "minimind-3",
        paths.expand_home("~/models/minimind-3"),
    ):
        if (candidate / "config.json").exists():
            return BaseRef(
                name=candidate.name,
                path=str(candidate),
                sha256=None,
                format="transformers",
                hidden_size=768,
                num_hidden_layers=8,
                tokenizer_path=str(candidate),
            )
    raise FileNotFoundError("没有可用的训练底座：请先导入 .pth 或在模型库登记 HF 目录")


def tokenizer_for(
    base: BaseRef, config: StudioConfig, task: TaskSpec | None = None
) -> TokenizerAdapter:
    candidate = base.tokenizer_path or str(config.minimind_model_dir)
    path = Path(candidate)
    if not (path / "tokenizer.json").exists():
        path = config.minimind_model_dir
    if not (path / "tokenizer.json").exists():
        raise FileNotFoundError(f"找不到 tokenizer: {candidate}")
    adapter = TokenizerAdapter.from_dir(path)
    # chat.template 显式指向文件时覆盖底座自带模板；体检的渲染长度必须与训练一致
    if task is not None:
        adapter.set_chat_template(task.chat_template_override())
    return adapter


def run_health(
    task: TaskSpec,
    dataset_path: Path,
    tokenizer: TokenizerAdapter,
    max_seq_len: int,
    base_tokenizer_dir: str | Path | None = None,
) -> HealthReport:
    rows = read_jsonl(dataset_path)
    report = run_checks(
        task,
        rows,
        tokenizer,
        max_seq_len=max_seq_len,
        dataset_path=dataset_path,
        base_tokenizer_dir=base_tokenizer_dir,
    )
    task_health = task.dir() / "health.json"
    task_health.parent.mkdir(parents=True, exist_ok=True)
    task_health.write_text(
        json.dumps(report.model_dump(mode="json"), ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return report


def _count_rows(path: Path) -> int:
    return len(read_jsonl(path)) if path.exists() else 0


def dataset_ref(task: TaskSpec, dataset_path: Path, rows: list[dict], report: HealthReport) -> DatasetRef:
    counts: dict[str, int] = {}
    for row in rows:
        call = target_call(row["conversations"])
        label = (call or {}).get("name") or "(content)"
        counts[label] = counts.get(label, 0) + 1
    return DatasetRef(
        file="dataset.jsonl",
        sha256=sha256_file(dataset_path),
        rows=len(rows),
        tokens_max=report.tokens_max,
        tokens_min=0,
        holdout_rows=_count_rows(task.dir() / "holdout.jsonl"),
        generalization_rows=_count_rows(task.dir() / "generalization.jsonl"),
        intents=dict(sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))),
    )


def create_run(
    task: TaskSpec,
    *,
    base: dict | str | None = None,
    hyperparams: dict | None = None,
    dataset: str | Path | None = None,
    tokenizer: TokenizerAdapter | None = None,
    config: StudioConfig | None = None,
    force: bool = False,
    queue_ok: bool = False,
) -> tuple[RunSpec, HealthReport]:
    """校验 → 体检 → 指纹 → 建 run 目录。block 时抛 :class:`HealthBlocked`。

    ``queue_ok=True`` 时不再因为「已有活动 run」而冲突（服务端排队用），
    新建的 run 以 ``queued`` 状态落盘，由 :class:`server.jobs.JobManager` 依次启动。
    """
    config = config or load_config()
    base_for_tokenizer = resolve_base(task, base=base, config=config)
    tokens = tokenizer or tokenizer_for(base_for_tokenizer, config, task)
    dataset_path = Path(dataset) if dataset else task.dir() / "dataset.jsonl"
    if not dataset_path.exists():
        raise FileNotFoundError(f"缺少数据集: {dataset_path}（先执行 build）")

    hp = HyperParams.model_validate(hyperparams or {})
    raw_eval = (hyperparams or {}).get("eval") if isinstance(hyperparams, dict) else None
    eval_params = EvalParams.model_validate(raw_eval if isinstance(raw_eval, dict) else {})
    if contract.enabled() and not eval_params.contract_normalize:
        # 环境变量只是「新建 run 时的便利开关」；之后一律以 run.yaml 记录的为准
        eval_params = eval_params.model_copy(update={"contract_normalize": True})
    report = run_health(task, dataset_path, tokens, hp.max_seq_len, base_tokenizer_dir=base_for_tokenizer.tokenizer_path)
    if report.verdict == "block" and not force:
        raise HealthBlocked(report)

    base_ref = resolve_base(task, base=base, config=config, tokenizer_dir=tokens.source)
    if base_ref.format == "minimind_pth" and not base_ref.resolved_path().exists():
        raise FileNotFoundError(f"底座不存在: {base_ref.resolved_path()}")

    engine_name = resolve_engine_name(base_ref.format, base.get("engine") if isinstance(base, dict) else None)
    # 落盘 / 进指纹的必须是生效值：0 只是「按引擎惯例取默认」的哨兵
    hp = hp.model_copy(
        update={"lora_alpha": effective_lora_alpha(engine_name, hp.lora_rank, hp.lora_alpha)}
    )
    fingerprint = run_fingerprint(
        task, sha256_file(dataset_path), base_ref, hp, engine_name, eval_params=eval_params
    )

    reusable = runs.find_reusable(fingerprint)
    if reusable is not None and not force:
        return reusable, report

    if not queue_ok:
        active = runs.active_run()
        if active is not None:
            raise RunConflict(active.run_id)

    rows = read_jsonl(dataset_path)
    spec = runs.create(
        task,
        base_ref,
        hp,
        engine=engine_name,
        fingerprint=fingerprint,
        eval_params=eval_params,
        dataset_source=dataset_path,
    )
    spec.dataset = dataset_ref(task, dataset_path, rows, report)
    spec.env.python = sys.version.split()[0]
    spec.save()
    runs.write_health(spec.run_id, report)

    # 评测用的两份留出数据：holdout（数据集内切出）+ generalization（新说法）
    for name in ("holdout.jsonl", "generalization.jsonl"):
        source = task.dir() / name
        if source.exists():
            shutil.copyfile(source, spec.dir() / name)

    # chat template 声明固化进 run 目录：事后改任务里的模板不该改变这次 run 的可复现性
    from .engines.base import materialize_chat_template

    materialize_chat_template(spec)
    return spec, report


# --------------------------------------------------------------------------- #
# 执行
# --------------------------------------------------------------------------- #
class RunPipeline:
    def __init__(
        self,
        run: RunSpec,
        task: TaskSpec,
        config: StudioConfig | None = None,
        emit: EventFn | None = None,
        log: LogFn | None = None,
    ):
        self.run = run
        self.task = task
        self.config = config or load_config()
        self.emit = emit or (lambda e: None)
        self.log = log or (lambda line: None)
        self.process = ProcessRunner()
        self.engine = get_engine(run.engine.name)

    # -- 事件 -------------------------------------------------------------- #
    def _on_event(self, event: dict) -> None:
        redact_event(event)
        self.emit(event)
        if event.get("t") == "log":
            self._log(event.get("line", ""))
        elif event.get("t") in ("error", "warn"):
            self._log(f"[{event.get('t')}] {event.get('message', '')}")

    def _log(self, line: str) -> None:
        if not line:
            return
        line = redact(line)
        runs.append_log(self.run.run_id, line)
        self.log(line)

    def cancel(self) -> None:
        self.process.cancel()

    # -- 主流程 ------------------------------------------------------------ #
    def execute(self, *, resume: bool = False) -> RunSpec:
        spec = self.run
        try:
            if resume:
                runs.set_status(spec, "queued")
            runs.set_status(spec, "preparing")
            spec.error = None  # 上一次失败/取消的错误不该留在这次成功的结果里
            spec.save()
            self.emit({"t": "stage", "stage": "preparing", "run_id": spec.run_id})
            self.engine.prepare(spec, self.config)
            self._log(
                f"prepare: rows={spec.dataset.rows} tokens_max={spec.dataset.tokens_max} "
                f"max_seq_len={spec.hyperparams.max_seq_len} engine={spec.engine.name}"
            )

            probe = self._run_stage("probe", probe=True, resume=resume)
            if probe is None:
                return self._fail({"code": "CANCELLED", "message": "已取消"})
            if probe.error:
                return self._fail(probe.error)
            probe_info = probe.probe or {}
            if probe_info and not probe_info.get("ok", True):
                suggestion = probe_info.get("suggested") or {}
                return self._fail(
                    {
                        "code": "VRAM",
                        "message": (
                            f"显存不足：预计峰值 {probe_info.get('peak_vram_mb')} MB / "
                            f"{probe_info.get('total_vram_mb')} MB"
                        ),
                        "suggested": suggestion,
                    }
                )
            self._log(
                f"probe: peak={probe_info.get('peak_vram_mb')} MB / {probe_info.get('total_vram_mb')} MB"
            )

            runs.set_status(spec, "training")
            trained = self._run_stage("training", probe=False, resume=resume)
            if trained is None:
                return self._fail({"code": "CANCELLED", "message": "已取消"})
            if trained.error:
                return self._fail(trained.error)
            if not (spec.dir() / "lora.pth").exists() and not (spec.dir() / "adapter").exists():
                return self._fail({"code": "NO_ARTIFACT", "message": "训练结束但没有产出 LoRA 权重"})

            runs.set_status(spec, "evaluating")
            evaluated = self._run_stage("evaluating", mode="eval")
            if evaluated is None:
                return self._fail({"code": "CANCELLED", "message": "已取消"})
            if evaluated.error:
                return self._fail(evaluated.error)

            report = self._aggregate_eval()
            spec.artifacts = [a["path"] for a in runs.artifacts(spec.run_id)]
            runs.set_status(spec, "done")
            self.emit(
                {
                    "t": "done",
                    "stage": "done",
                    "run_id": spec.run_id,
                    "verdict": "pass" if report.release_gate.passed else "warn",
                    "eval": report.overall,
                    "gate": report.gate.model_dump(mode="json"),
                    "holdoutGate": report.holdout_gate.model_dump(mode="json"),
                    "releaseGate": report.release_gate.model_dump(mode="json"),
                    "artifacts": spec.artifacts,
                }
            )
            self._log(
                f"done: {json.dumps(report.overall, ensure_ascii=False)} "
                f"release_gate={'PASS' if report.release_gate.passed else 'FAIL:' + ','.join(report.release_gate.failed)} "
                f"segments={'+'.join(report.evaluated_segments)}"
            )
            return spec
        except Exception as exc:  # noqa: BLE001 - 任何异常都要落到 failed
            return self._fail({"code": "PIPELINE", "message": f"{type(exc).__name__}: {exc}"})

    def _fail(self, error: dict) -> RunSpec:
        spec = self.run
        if self.process.cancelled:
            spec.status = "cancelled"
            spec.error = {"code": "CANCELLED", "message": "用户取消"}
        else:
            spec.status = "failed"
            spec.error = {
                "code": error.get("code", "FAILED"),
                "message": redact(str(error.get("message", ""))),
            }
        spec.save()
        event = {
            "t": "error",
            "code": spec.error["code"],
            "message": spec.error["message"],
            "stage": spec.status,
        }
        if error.get("suggested"):
            event["suggested"] = error["suggested"]
        self.emit(event)
        self._log(f"failed: {spec.error}")
        return spec

    # -- 子进程 ------------------------------------------------------------ #
    def _run_stage(
        self, stage: str, *, probe: bool = False, resume: bool = False, mode: str | None = None
    ) -> ProcessResult | None:
        env = dict(os.environ)
        env["MINIMIND_STUDIO_HOME"] = str(paths.home())
        env["PYTHONIOENCODING"] = "utf-8"
        env["PYTHONUNBUFFERED"] = "1"

        if stage == "evaluating":
            cmd = self.engine.eval_cmd(self.run, self.config)
        else:
            cmd = self.engine.train_cmd(self.run, self.config, probe=probe, resume=resume)
        merged_env = {**env, **cmd.env}
        self._log(f"exec: {' '.join(cmd.argv)}")
        timeouts = {
            "probe": getattr(self.config, "probe_timeout_s", 600.0),
            "training": getattr(self.config, "train_timeout_s", 14400.0),
            "evaluating": getattr(self.config, "eval_timeout_s", 3600.0),
        }
        timeout = float(timeouts.get(stage) or 0) or None
        # 子进程运行期间周期性写心跳：监督进程一旦被强杀，心跳就会过期，
        # 下次启动 / CLI 直跑才能把这条 run 判死，而不是永远卡在 training。
        runs.touch_heartbeat(self.run.run_id)
        stop_beat = threading.Event()

        def _beat() -> None:
            while not stop_beat.wait(15):
                runs.touch_heartbeat(self.run.run_id)

        beater = threading.Thread(target=_beat, name=f"hb-{stage}", daemon=True)
        beater.start()
        try:
            result = self.process.run(
                cmd.argv,
                cwd=cmd.cwd,
                env=merged_env,
                on_event=self._on_event,
                on_log=self._log,
                timeout=timeout,
            )
        finally:
            stop_beat.set()
        if self.process.timed_out:
            result.error = {
                "code": "TIMEOUT",
                "message": f"{stage} 超过 {timeout:.0f}s 未完成，已终止子进程（可调 config.yaml 的 *_timeout_s）",
            }
            return result
        if self.process.cancelled:
            return None
        if result.code != 0 and result.error is None:
            tail = " | ".join(result.stderr_tail[-5:])
            result.error = {
                "code": f"EXIT_{result.code}",
                "message": f"{stage} 子进程异常退出（{result.code}）: {tail[:600]}",
            }
        return result

    # -- 评测聚合 ---------------------------------------------------------- #
    def _aggregate_eval(self):
        # 聚合阶段要与评测子进程用同一个归一化开关（子进程由 env_for 继承）
        contract.apply_for(self.run.eval)
        raw = read_raw(self.run.dir() / "eval_raw.jsonl")
        backtest = [r for r in raw if r.get("kind") == "backtest"]
        general = [r for r in raw if r.get("kind") == "generalization"]
        holdout = [r for r in raw if r.get("kind") == "holdout"]
        report = aggregate(backtest, self.run, self.task, general, holdout)
        runs.write_eval(self.run.run_id, report)
        return report


def execute_run(
    run: RunSpec,
    task: TaskSpec,
    *,
    config: StudioConfig | None = None,
    emit: EventFn | None = None,
    log: LogFn | None = None,
    resume: bool = False,
) -> RunSpec:
    return RunPipeline(run, task, config=config, emit=emit, log=log).execute(resume=resume)


# --------------------------------------------------------------------------- #
# 推理（Playground）
# --------------------------------------------------------------------------- #
class InferError(RuntimeError):
    """推理失败：``code`` 供 API 直接翻译成错误码。"""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code
        self.message = message


def infer_cmd(
    run: RunSpec,
    config: StudioConfig,
    prompt: str,
    *,
    max_new_tokens: int = 96,
    temperature: float = 0.0,
    top_p: float = 0.95,
    top_k: int = 50,
) -> list[str]:
    """拼推理子进程命令（不执行），测试与 CLI 都复用。"""
    argv = [
        config.python_exe(),
        "-m",
        "core.engines.infer_runner",
        "--run-dir",
        str(run.dir()),
        "--prompt",
        prompt,
        "--max-new-tokens",
        str(max_new_tokens),
        "--temperature",
        str(temperature),
        "--top-p",
        str(top_p),
        "--top-k",
        str(top_k),
    ]
    return argv


def infer(
    run: RunSpec,
    task: TaskSpec,
    prompt: str,
    *,
    config: StudioConfig | None = None,
    max_new_tokens: int = 96,
    temperature: float = 0.0,
    top_p: float = 0.95,
    top_k: int = 50,
    runner: ProcessRunner | None = None,
) -> dict:
    """跑一次 playground 推理，返回 ``{ok, text, pred, parsed, elapsed_s, peak_vram_mb}``。"""
    config = config or load_config()
    text = (prompt or "").strip()
    if not text:
        raise InferError("EMPTY_PROMPT", "prompt 不能为空")

    env = dict(os.environ)
    env["MINIMIND_STUDIO_REPO"] = str(config.repo_path())
    env["MINIMIND_STUDIO_HOME"] = str(paths.home())
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONUNBUFFERED"] = "1"

    argv = infer_cmd(
        run,
        config,
        text,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_p=top_p,
        top_k=top_k,
    )
    proc = runner or ProcessRunner()
    result = proc.run(
        argv,
        cwd=paths.REPO_ROOT,
        env=env,
        timeout=getattr(config, "infer_timeout_s", 300.0),
    )
    payload = result.events[-1] if result.events else None
    if payload is None:
        tail = " | ".join(result.stderr_tail[-4:])
        if result.cancelled:
            raise InferError("CANCELLED", "推理被取消")
        raise InferError("NO_RESULT", f"推理没有返回结果（退出码 {result.code}）: {tail[:400]}")
    if payload.get("t") == "error":
        raise InferError(payload.get("code", "INFER"), payload.get("message", "推理失败"))
    return {
        "ok": True,
        "runId": run.run_id,
        "prompt": text,
        **{k: payload.get(k) for k in ("text", "pred", "parsed", "elapsed_s", "peak_vram_mb")},
    }


# --------------------------------------------------------------------------- #
# 便捷入口（CLI）
# --------------------------------------------------------------------------- #
def start_run(
    task: TaskSpec,
    *,
    base=None,
    hyperparams=None,
    dataset=None,
    tokenizer_dir=None,
    wait: bool = True,
    on_event: EventFn | None = None,
    tokenizer=None,
) -> dict:
    config = load_config()
    spec, report = create_run(
        task,
        base=base,
        hyperparams=hyperparams,
        dataset=dataset,
        tokenizer=tokenizer,
        config=config,
    )
    if spec.status == "done" and matches(spec, spec.fingerprint):
        return {
            "ok": True,
            "reuse": True,
            "runId": spec.run_id,
            "health": report.model_dump(mode="json"),
        }
    final = execute_run(spec, task, config=config, emit=on_event, resume=False)
    return {
        "ok": final.status == "done",
        "runId": final.run_id,
        "status": final.status,
        "error": final.error,
        "health": report.model_dump(mode="json"),
        "artifacts": runs.artifacts(final.run_id),
    }
