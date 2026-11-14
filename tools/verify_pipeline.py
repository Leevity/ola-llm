"""正式环境端到端验收：导入数据 → 体检 → 训练 → 三段评测 → 导出 → manifest。

与 ``verify_e2e.py``（HTTP 层）互补：这个脚本直接走 core 库，覆盖真 GPU 训练、
三段评测、导出产物与发布包校验。默认只读仓库模板、只写 HOME 运行时目录。

用法（Windows / Linux 通用）::

    python tools/verify_pipeline.py --epochs 1 --batch-size 8   # 快速链路冒烟 + 测速
    python tools/verify_pipeline.py --epochs 30 --batch-size 8   # 完整基线训练

``--base`` 给原生 .pth 时，务必同时给 ``--tokenizer`` 指向**该底座配套**的
minimind 仓库 model/ 目录：HF 版 minimind-3 的 tokenizer.json 与上游并不相同，
混用会让训练 / 评测 / 推理的 token id 不一致（体检 tokenizer.consistency 会拦截）。
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from core import bootstrap, paths, runs as runs_pkg, tasks as tasks_pkg  # noqa: E402
from core.build import BUILD_VERSION  # noqa: E402
from core.config import load as load_config  # noqa: E402
from core.services import run_health, start_run  # noqa: E402
from core.tokens import TokenizerAdapter  # noqa: E402


def _step(event: dict) -> None:
    kind = event.get("t")
    if kind == "step":
        if event.get("step") == 1 or event.get("step") % 20 == 0:
            print(
                f"  step {event.get('step')}/{event.get('total_steps')} "
                f"loss={event.get('loss')} sec/step={event.get('sec_per_step')} "
                f"eta={event.get('eta_s')}s vram={event.get('gpu_mem_mb')}MB",
                flush=True,
            )
    elif kind in ("stage", "epoch", "warn", "error", "done", "probe"):
        print(f"[{kind}] {json.dumps(event, ensure_ascii=False)[:400]}", flush=True)


def _count(path: Path) -> int:
    if not path.exists():
        return 0
    return sum(1 for line in path.read_text(encoding="utf-8").splitlines() if line.strip())


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task-id", default="ola-router-v2")
    parser.add_argument("--dataset", default=str(ROOT / "legacy" / "data" / "sft_router_v2.jsonl"))
    parser.add_argument("--base", default="")
    parser.add_argument("--tokenizer", default="")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--max-seq-len", type=int, default=2900)
    parser.add_argument("--lora-rank", type=int, default=16)
    parser.add_argument("--pad-strategy", choices=["fixed", "bucket"], default="bucket")
    parser.add_argument("--skip-export", action="store_true")
    parser.add_argument(
        "--rebuild",
        action="store_true",
        help="删除同名任务后重新导入数据集（切分/泛化口径变化后必须加，否则会沿用旧 build.json）",
    )
    parser.add_argument("--report", default="")
    args = parser.parse_args()

    config = load_config()
    home = paths.home()
    dataset = Path(args.dataset)
    if not dataset.exists():
        raise SystemExit(f"数据集不存在: {dataset}")
    print(f"HOME     : {home}")
    print(f"repo     : {config.repo_path()}")
    print(f"dataset  : {dataset} ({_count(dataset)} 行)")
    print(f"device   : {'CUDA' if _cuda() else 'CPU'}", flush=True)

    # 底座与 tokenizer 必须配套；两者都不给时按 README 的「登记 HF 底座」路径走
    tokenizer_dir = Path(args.tokenizer) if args.tokenizer else None
    base = None
    if args.base:
        base_path = Path(args.base)
        if not base_path.exists():
            raise SystemExit(f"底座不存在: {base_path}")
        fmt = "minimind_pth" if base_path.suffix == ".pth" else "transformers"
        if tokenizer_dir is None:
            tokenizer_dir = Path(config.minimind_model_dir) if fmt == "minimind_pth" else base_path
        base = {
            "name": base_path.stem,
            "path": str(base_path),
            "format": fmt,
            "tokenizer_path": str(tokenizer_dir),
            "hidden_size": 768,
            "num_hidden_layers": 8,
        }
    if tokenizer_dir is None:
        for candidate in (config.minimind_model_dir, ROOT.parent / "models" / "minimind-3"):
            if (candidate / "tokenizer.json").exists():
                tokenizer_dir = candidate
                break
    if tokenizer_dir is None or not (tokenizer_dir / "tokenizer.json").exists():
        raise SystemExit("找不到 tokenizer：用 --tokenizer 指定目录")
    print(f"base     : {base['path'] if base else '(任务登记的默认底座)'}")
    print(f"tokenizer: {tokenizer_dir}", flush=True)

    # 0. 本脚本没有服务实例，进程被关窗口 / kill 后没人收尾，run 会永远卡在
    #    training 并让后续 create_run 撞 RunConflict。只清理心跳确实过期的。
    stale = runs_pkg.mark_interrupted(
        "验收脚本接手时发现该 run 已无进程推进", only_stale=True
    )
    if stale:
        print(f"recover  : 已收尾僵尸 run {', '.join(stale)}")
    else:
        active = runs_pkg.active_run()
        if active is not None:
            raise SystemExit(
                f"有一个仍在推进的 run {active.run_id}（{active.status}），"
                "请等它结束或先取消，避免两个进程同时占显卡"
            )

    # 1. 任务与数据集（幂等：已有任务不再重建，避免覆盖模板 / catalog）
    if args.rebuild:
        # 切分/泛化口径改过之后必须重建，否则会拿着旧 build.json 训练，
        # 而且 generalization.jsonl 会一直是 0 行（release_gate 永远 missing）。
        try:
            tasks_pkg.delete(args.task_id)
            print(f"task     : 已删除旧任务 {args.task_id}（--rebuild）")
        except PermissionError as exc:
            raise SystemExit(
                f"{exc}\n该任务已被历史 run 引用，不能就地重建；请换一个 --task-id（如 xxx-v3）"
            ) from exc
        except (KeyError, FileNotFoundError, ValueError):
            pass
    try:
        task = tasks_pkg.get(args.task_id)
        print(f"task     : 复用 {task.id}")
    except (KeyError, FileNotFoundError, ValueError):
        print("task     : 首次导入…", flush=True)
        result = bootstrap.import_legacy(
            dataset, task_id=args.task_id, tokenizer_dir=tokenizer_dir
        )
        task = tasks_pkg.get(result["taskId"])
        print(f"           {json.dumps(result['import'], ensure_ascii=False)[:300]}")

    build_report = task.dir() / "build.json"
    if build_report.exists():
        meta = json.loads(build_report.read_text(encoding="utf-8"))
        version = meta.get("build_version")
        print(
            f"build    : version={version} generalization={meta.get('generalization_rows')}"
            f" source={meta.get('generalization_source')}"
        )
        if version != BUILD_VERSION:
            print(
                f"           [warn] 该任务是 build v{version} 建的，当前口径是 v{BUILD_VERSION}；"
                "加 --rebuild 重跑才能得到三段评测样本"
            )

    for name in ("dataset.jsonl", "holdout.jsonl", "generalization.jsonl"):
        print(f"  {name:22s} {_count(task.dir() / name)} 行")

    # 2. 体检：block 会让 create_run 抛 HealthBlocked，这里先显式打印一次
    adapter = TokenizerAdapter.from_dir(tokenizer_dir)
    adapter.set_chat_template(task.chat_template_override())
    report = run_health(
        task,
        task.dir() / "dataset.jsonl",
        adapter,
        args.max_seq_len,
        base_tokenizer_dir=(base or {}).get("tokenizer_path"),
    )
    print(f"health   : verdict={report.verdict} checks={len(report.checks)}")
    for check in report.checks:
        if check.level in ("block", "warn"):
            print(f"  [{check.level}] {check.id}: {check.message}")
    if report.verdict == "block":
        print("体检 block，终止（先修数据，不要 force）")
        return 2

    # 3. 训练 + 三段评测
    hp = {
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "learning_rate": args.lr,
        "max_seq_len": args.max_seq_len,
        "lora_rank": args.lora_rank,
        "pad_strategy": args.pad_strategy,
        "seed": 42,
    }
    started = time.time()
    print(f"\n=== train: {args.epochs} epochs / batch {args.batch_size} / {args.pad_strategy} ===", flush=True)
    outcome = start_run(
        task,
        base=base,
        hyperparams=hp,
        tokenizer=adapter,
        wait=True,
        on_event=_step,
    )
    elapsed = round(time.time() - started, 1)
    print(f"\n=== 结果 ({elapsed}s) ===\n{json.dumps({k: v for k, v in outcome.items() if k != 'health'}, ensure_ascii=False, indent=2)[:1200]}", flush=True)

    run_id = outcome.get("runId")
    summary: dict = {"ok": outcome.get("ok"), "runId": run_id, "elapsed_s": elapsed, "health": report.verdict}
    if run_id:
        run_dir = paths.run_dir(run_id)
        eval_path = run_dir / "eval.json"
        if eval_path.exists():
            ev = json.loads(eval_path.read_text(encoding="utf-8"))
            summary["mode"] = ev.get("mode")
            summary["split_version"] = ev.get("split_version")
            for seg in ("overall", "holdout", "generalization"):
                if seg in ev:
                    summary[seg] = {
                        k: v for k, v in ev[seg].items()
                        if k in ("total", "correct", "intent_accuracy", "param_exact", "parse_failure", "accuracy")
                    }
            summary["release_gate"] = ev.get("release_gate", ev.get("holdout_gate"))
            print("\n=== 三段评测 ===")
            print(json.dumps({k: summary[k] for k in ("mode", "split_version", "overall", "holdout", "generalization", "release_gate") if k in summary}, ensure_ascii=False, indent=2), flush=True)

        # 4. 导出 + manifest（lora / merged 不需要 llama.cpp）
        if not args.skip_export and (run_dir / "lora.pth").exists():
            from core import publish
            from core.engines.convert import export as export_pkg

            spec = runs_pkg.load(run_id)
            print("\n=== export: lora,merged ===", flush=True)
            exported = export_pkg.run_export(spec, config, ["lora", "merged"])
            summary["export"] = exported
            print(json.dumps(exported, ensure_ascii=False)[:600], flush=True)

            manifest = publish.build_manifest(spec, task)
            problems = publish.verify_manifest(manifest, spec.dir())
            summary["manifest_files"] = len(manifest.get("files", []))
            summary["manifest_problems"] = problems
            print(f"manifest: {len(manifest.get('files', []))} 个文件, 校验问题 {problems}", flush=True)

    if args.report:
        out = Path(args.report)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"报告: {out}")
    return 0 if outcome.get("ok") else 1


def _cuda() -> bool:
    try:
        import torch

        return torch.cuda.is_available()
    except Exception:
        return False


if __name__ == "__main__":
    raise SystemExit(main())
