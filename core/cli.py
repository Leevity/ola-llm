"""CLI：``python -m core.cli <command>``。每个子命令都能独立跑，不依赖服务。"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import paths
from . import build as build_pkg
from .analyze import analyze_source, analyze_task
from .check import run_checks
from .config import load as load_config
from .spec import HealthReport, HyperParams, TaskSpec, dump_yaml, load_yaml, now_iso, sha256_file
from .tokens import TokenizerAdapter


def _print(obj) -> None:
    print(json.dumps(obj, ensure_ascii=False, indent=2))


def _tokenizer_dir(task: TaskSpec | None = None) -> Path:
    """体检用 tokenizer：优先任务底座登记的目录，其次 config 指向的 minimind 仓库。"""
    config = load_config()
    if task is not None:
        try:
            from . import models

            entry = models.get(task.base)
            if entry.tokenizer_path and Path(entry.tokenizer_path).exists():
                return Path(entry.tokenizer_path)
        except (KeyError, FileNotFoundError):
            pass
    candidate = config.minimind_model_dir
    if not (candidate / "tokenizer.json").exists():
        raise SystemExit(f"找不到 tokenizer：{candidate}（用 --tokenizer 指定）")
    return candidate


# --------------------------------------------------------------------------- #
# analyze
# --------------------------------------------------------------------------- #
def cmd_analyze(args) -> int:
    if args.source:
        _print(analyze_source(args.source))
    elif args.task:
        task = TaskSpec.load(args.task)
        _print(analyze_task(task, _tokenizer_dir(task)))
    else:
        raise SystemExit("需要 --source 或 --task")
    return 0


# --------------------------------------------------------------------------- #
# build
# --------------------------------------------------------------------------- #
def cmd_build(args) -> int:
    task = TaskSpec.load(args.task)
    tokenizer_dir = Path(args.tokenizer) if args.tokenizer else _tokenizer_dir(task)
    if args.from_jsonl:
        result = build_pkg.import_jsonl(task, Path(args.from_jsonl), tokenizer_dir)
    elif args.mode == "llm":
        import asyncio

        result = asyncio.run(build_pkg.build_from_llm(task, tokenizer_dir, per_intent=args.per_intent))
    elif args.mode == "both":
        import asyncio

        result = asyncio.run(build_pkg.build_from_llm(task, tokenizer_dir, per_intent=args.per_intent))
        result["template"] = build_pkg.build_from_template(task, tokenizer_dir, merged_with_existing=True)
    else:
        result = build_pkg.build_from_template(task, tokenizer_dir, seed=args.seed)
    _print(result)
    return 0


# --------------------------------------------------------------------------- #
# check
# --------------------------------------------------------------------------- #
def cmd_check(args) -> int:
    from .data import read_jsonl

    task = TaskSpec.load(args.task)
    tokenizer = TokenizerAdapter.from_dir(args.tokenizer or _tokenizer_dir(task))
    dataset_path = Path(args.dataset) if args.dataset else task.dir() / "dataset.jsonl"
    if not dataset_path.exists():
        raise SystemExit(f"数据集不存在: {dataset_path}")
    rows = read_jsonl(dataset_path)
    report = run_checks(
        task,
        rows,
        tokenizer,
        max_seq_len=args.max_seq_len,
        dataset_path=dataset_path,
    )
    target = Path(args.out) if args.out else task.dir() / "health.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(report.model_dump(mode="json"), ensure_ascii=False, indent=2), encoding="utf-8")

    colors = {"pass": "PASS", "warn": "WARN", "block": "BLOCK"}
    print(f"verdict = {colors[report.verdict]}  rows={report.dataset_rows}  "
          f"tokens_max={report.tokens_max}  max_seq_len={report.max_seq_len}  "
          f"suggested={report.suggested_max_seq_len}")
    for check in report.checks:
        line = f"  [{colors[check.level]:5s}] {check.id:22s} {check.message}"
        print(line)
        if check.level != "pass" and check.fix:
            print(f"          → {check.fix}")
    print(f"\n报告: {target}")
    return 1 if report.verdict == "block" and args.strict else 0


# --------------------------------------------------------------------------- #
# run
# --------------------------------------------------------------------------- #
def cmd_run(args) -> int:
    from . import runs as runs_pkg
    from .services import execute_run, start_run  # 延迟导入，避免 CLI 冷启动就加载服务

    if args.resume:
        spec = runs_pkg.load(args.resume)
        task = TaskSpec.load(spec.task_id)
        final = execute_run(spec, task, resume=True, emit=lambda e: _print_event(e))
        _print(
            {
                "ok": final.status == "done",
                "runId": final.run_id,
                "status": final.status,
                "error": final.error,
                "artifacts": runs_pkg.artifacts(final.run_id),
            }
        )
        return 0 if final.status == "done" else 1

    task = TaskSpec.load(args.task)
    tokenizer_dir = Path(args.tokenizer) if args.tokenizer else _tokenizer_dir(task)
    hp = HyperParams(
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        max_seq_len=args.max_seq_len,
        lora_rank=args.lora_rank,
        dtype=args.dtype,
        seed=args.seed,
        pad_strategy=args.pad_strategy,
    )
    if args.base:
        base_path = Path(args.base)
        base_format = "minimind_pth" if base_path.suffix == ".pth" else "transformers"
        base = {
            "name": base_path.stem,
            "path": str(base_path),
            "format": base_format,
            "tokenizer_path": str(tokenizer_dir),
            "hidden_size": args.hidden_size,
            "num_hidden_layers": args.layers,
            "use_moe": bool(args.use_moe),
        }
    else:
        base = None

    result = start_run(
        task,
        base=base,
        hyperparams=hp.model_dump(),
        dataset=args.dataset,
        tokenizer_dir=str(tokenizer_dir),
        wait=True,
        on_event=lambda e: _print_event(e),
        tokenizer=args.tokenizer_dir_override,
    )
    _print(result)
    return 0 if result.get("ok") else 1


def _print_event(event: dict) -> None:
    kind = event.get("t")
    if kind == "step":
        print(
            f"  step {event['step']}/{event['total_steps']}  loss={event['loss']:.4f}  "
            f"lr={event['lr']:.2e}  eta={event['eta_s']}s  vram={event['gpu_mem_mb']}MB"
        )
    elif kind == "eval_step":
        print(f"  eval {event['step']}/{event['total_steps']}  eta={event['eta_s']}s")
    elif kind in ("stage", "info", "epoch", "warn", "error", "done"):
        print(f"[{kind}] {json.dumps(event, ensure_ascii=False)}")
    elif kind == "log":
        print(event.get("line", ""))


# --------------------------------------------------------------------------- #
# 其它
# --------------------------------------------------------------------------- #
def cmd_env(args) -> int:
    from .envcheck import check

    _print(check(force=args.recheck))
    return 0


def cmd_models(args) -> int:
    from . import models

    if args.add:
        entry = models.add_local(
            args.add, name=args.name, linked=not args.copy, source=args.source or "local"
        )
        _print(entry.__dict__)
        return 0
    for entry in models.list_models():
        print(
            f"{entry.id:42s} {entry.format:13s} {entry.bytes / 1e6:8.1f} MB  "
            f"{'ok ' if entry.exists() else 'MISSING'}  {entry.path}"
        )
    return 0


def cmd_tasks(args) -> int:
    from . import tasks

    if args.import_:
        task = tasks.create(load_yaml(Path(args.import_)))
        print(f"已创建任务 {task.id} → {task.dir()}")
        return 0
    for item in tasks.list_tasks():
        print(f"{item.get('id'):32s} rows={item.get('datasetRows', 0):4d}  pending={item.get('pendingReview', 0)}")
    return 0


# --------------------------------------------------------------------------- #
# export / infer / compare / schema / mistakes
# --------------------------------------------------------------------------- #
def cmd_export(args) -> int:
    from . import runs as runs_pkg
    from .engines.convert import export as export_pkg

    spec = runs_pkg.load(args.run)
    formats = [f.strip() for f in args.formats.split(",") if f.strip()]
    unknown = [f for f in formats if f not in export_pkg.FORMATS]
    if unknown:
        raise SystemExit(f"未知格式 {unknown}，可选 {list(export_pkg.FORMATS)}")
    if not args.wait:
        cmd = export_pkg.export_cmd(spec, load_config(), formats)
        print("导出命令（未执行，加 --wait 同步跑）：")
        print("  " + " ".join(cmd["argv"]))
        return 0

    result = export_pkg.run_export(
        spec,
        load_config(),
        formats,
        on_event=_print_event,
        on_log=lambda line: print(line),
    )
    _print({"runId": spec.run_id, "formats": formats, **result})
    return 0 if result["returncode"] == 0 and not result.get("error") else 1


def cmd_infer(args) -> int:
    from . import runs as runs_pkg
    from .services import InferError, infer

    spec = runs_pkg.load(args.run)
    if spec.status != "done":
        raise SystemExit(f"run 尚未完成（{spec.status}），没有可用的 LoRA")
    task = TaskSpec.load(spec.task_id)
    try:
        result = infer(
            spec,
            task,
            args.prompt,
            config=load_config(),
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_p=args.top_p,
            top_k=args.top_k,
        )
    except InferError as exc:
        print(f"[{exc.code}] {exc.message}", file=sys.stderr)
        return 1
    print(f"prompt: {result['prompt']}")
    print(f"耗时 {result['elapsed_s']}s" + (f"，峰值显存 {result['peak_vram_mb']} MB" if result.get("peak_vram_mb") else ""))
    if result.get("pred"):
        print(f"解析: {json.dumps(result['pred'], ensure_ascii=False)}")
    else:
        print("解析: 失败（输出不是合法 tool_call）")
    print("原始输出:")
    print(result.get("text") or "(空)")
    return 0 if result.get("parsed") else 1


def cmd_compare(args) -> int:
    from . import runs as runs_pkg
    from .compare import compare, format_text

    try:
        spec_a = runs_pkg.load(args.a)
        spec_b = runs_pkg.load(args.b)
    except FileNotFoundError as exc:
        raise SystemExit(str(exc)) from exc
    try:
        task = TaskSpec.load(spec_a.task_id) if spec_a.task_id == spec_b.task_id else None
    except FileNotFoundError:
        task = None
    result = compare(spec_a, spec_b, task)
    if args.json:
        _print(result)
    else:
        print(format_text(result))
    return 0


def cmd_schema(args) -> int:
    from .build.review import dataset_rows
    from .schema import build_schema, derive_schema, describe, summary

    task = TaskSpec.load(args.task)
    derived = derive_schema(task.tools(), dataset_rows(task))
    print(json.dumps(summary(derived), ensure_ascii=False, indent=2))
    print()
    print(describe(derived, only_missing=not args.apply))
    if not args.apply:
        print("\n（只推导，不改 tools.json；要写回请加 --apply，会让 tools_sha256 变化）")
        return 0

    tools = task.tools()
    changed = 0
    for tool in tools:
        fn = tool.get("function") if isinstance(tool, dict) else None
        if not isinstance(fn, dict):
            continue
        name = fn.get("name")
        if not name or fn.get("parameters") or not derived.get(name, {}).get("properties"):
            continue
        fn["parameters"] = build_schema(name, derived)
        changed += 1
    if changed:
        task.write_text(task.tools_file, json.dumps(tools, ensure_ascii=False, indent=2))
    print(f"\n已写回 {changed} 个工具的 parameters → {task.dir() / task.tools_file}")
    return 0


def cmd_mistakes(args) -> int:
    from . import runs as runs_pkg
    from .build.mistakes import mistake_summary, requeue_mistakes

    spec = runs_pkg.load(args.run)
    task = TaskSpec.load(spec.task_id)
    before = mistake_summary(spec, task)
    _print(before)
    if not args.requeue:
        return 0
    if spec.status != "done":
        raise SystemExit(f"run 尚未完成（{spec.status}），没有评测结果可回灌")
    result = requeue_mistakes(task, spec)
    _print(result)
    return 0


# --------------------------------------------------------------------------- #
def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="minimind-studio", description="MiniMind Studio CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("analyze", help="推断数据集类型与需求量")
    p.add_argument("--source")
    p.add_argument("--task")
    p.set_defaults(func=cmd_analyze)

    p = sub.add_parser("build", help="生成 dataset.jsonl")
    p.add_argument("--task", required=True)
    p.add_argument("--mode", choices=["template", "llm", "both"], default="template")
    p.add_argument("--from-jsonl", dest="from_jsonl")
    p.add_argument("--per-intent", type=int, default=None)
    p.add_argument("--tokenizer")
    p.add_argument("--seed", type=int, default=42)
    p.set_defaults(func=cmd_build)

    p = sub.add_parser("check", help="跑体检并写 health.json")
    p.add_argument("--task", required=True)
    p.add_argument("--dataset")
    p.add_argument("--tokenizer")
    p.add_argument("--max-seq-len", type=int, default=2700)
    p.add_argument("--out")
    p.add_argument("--strict", action="store_true", help="block 时以退出码 1 结束")
    p.set_defaults(func=cmd_check)

    p = sub.add_parser("run", help="完整跑一次训练 + 评测")
    p.add_argument("--task")
    p.add_argument("--resume", help="从指定 run 的 resume.pth 续训")
    p.add_argument("--base", help="底座 .pth 或 transformers 目录")
    p.add_argument("--dataset", help="覆盖任务目录下的 dataset.jsonl")
    p.add_argument("--tokenizer")
    p.add_argument("--hidden-size", type=int, default=768)
    p.add_argument("--layers", type=int, default=8)
    p.add_argument("--use-moe", type=int, default=0)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--max-seq-len", type=int, default=2700)
    p.add_argument("--lora-rank", type=int, default=16)
    p.add_argument("--dtype", default="float16", choices=["float16", "bfloat16"])
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--pad-strategy", default="fixed", choices=["fixed", "bucket"])
    p.add_argument("--tokenizer-dir-override", dest="tokenizer_dir_override", default=None)
    p.set_defaults(func=cmd_run)

    p = sub.add_parser("export", help="导出 LoRA / 合并权重 / GGUF / Ollama")
    p.add_argument("--run", required=True)
    p.add_argument("--formats", default="lora,merged")
    p.add_argument("--wait", action="store_true", help="同步等待并实时打印事件")
    p.set_defaults(func=cmd_export)

    p = sub.add_parser("infer", help="用某个 run 的 LoRA 跑一句话（Playground）")
    p.add_argument("--run", required=True)
    p.add_argument("--prompt", required=True)
    p.add_argument("--max-new-tokens", type=int, default=96)
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--top-p", type=float, default=0.95)
    p.add_argument("--top-k", type=int, default=50)
    p.set_defaults(func=cmd_infer)

    p = sub.add_parser("compare", help="对比两条已完成的 run")
    p.add_argument("--a", required=True, help="基准 run")
    p.add_argument("--b", required=True, help="新版 run")
    p.add_argument("--json", action="store_true", help="输出原始 JSON 而不是表格")
    p.set_defaults(func=cmd_compare)

    p = sub.add_parser("schema", help="从数据推导工具参数 schema（只展示，不写回）")
    p.add_argument("--task", required=True)
    p.add_argument("--apply", action="store_true", help="把推导结果写回 tools.json（会改 tools_sha256）")
    p.set_defaults(func=cmd_schema)

    p = sub.add_parser("mistakes", help="查看 / 回灌某个 run 的错例")
    p.add_argument("--run", required=True)
    p.add_argument("--requeue", action="store_true", help="把错例放进审核队列")
    p.set_defaults(func=cmd_mistakes)

    p = sub.add_parser("env", help="依赖检测")
    p.add_argument("--recheck", action="store_true")
    p.set_defaults(func=cmd_env)

    p = sub.add_parser("models", help="本地模型库")
    p.add_argument("--add")
    p.add_argument("--name")
    p.add_argument("--source")
    p.add_argument("--copy", action="store_true")
    p.set_defaults(func=cmd_models)

    p = sub.add_parser("tasks", help="任务列表 / 导入")
    p.add_argument("--import", dest="import_")
    p.set_defaults(func=cmd_tasks)

    args = parser.parse_args(argv)
    paths.ensure_layout()
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
