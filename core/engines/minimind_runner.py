"""minimind 原生引擎：复用上游 ``trainer/`` 与 ``model/``，只自建训练循环。

上游 ``train_lora.py`` 的参数、LoRA 应用方式（只作用于 in==out 的 Linear）、
``save_lora`` 的键名格式全部保持不变；区别只有三点：

1. 每步向 stdout 打印一行 JSON 事件（stderr 仍保留上游日志）；
2. 支持 ``--probe`` 只跑 1 步实测显存；
3. 支持 ``--resume`` 从 ``run/resume.pth`` 续训，以及按 epoch 存档。
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

from core.engines import padding

RUN_DIR = None
EVENT_OUT = None


def emit(obj: dict) -> None:
    """训练事件走独立的 stdout 副本；库里的 print 全部被赶到 stderr。"""
    EVENT_OUT.write(json.dumps(obj, ensure_ascii=False) + "\n")
    EVENT_OUT.flush()


def _isolate_stdout() -> None:
    """把 fd1 指向 stderr，避免上游 Logger/print 污染 JSON 事件流。"""
    global EVENT_OUT, _ORIGINAL_STDOUT
    if EVENT_OUT is not None:
        return
    _ORIGINAL_STDOUT = os.fdopen(os.dup(1), "w", encoding="utf-8", buffering=1)
    EVENT_OUT = _ORIGINAL_STDOUT
    os.dup2(2, 1)
    sys.stdout = sys.stderr


def _load_repo(repo: str) -> dict:
    if not repo:
        raise RuntimeError("缺少 minimind 仓库路径（MINIMIND_STUDIO_REPO）")
    repo = os.path.abspath(repo)
    if repo not in sys.path:
        sys.path.insert(0, repo)
    os.chdir(repo)  # 上游用相对路径 ../out、./model、./dataset
    import datasets  # noqa: F401  # Windows pyarrow/torch DLL 顺序问题
    import torch
    from model.model_lora import apply_lora, load_lora, save_lora
    from model.model_minimind import MiniMindConfig, MiniMindForCausalLM
    from dataset.lm_dataset import SFTDataset, post_processing_chat, pre_processing_chat
    from trainer.trainer_utils import get_lr, setup_seed

    return {
        "torch": torch,
        "apply_lora": apply_lora,
        "load_lora": load_lora,
        "save_lora": save_lora,
        "MiniMindConfig": MiniMindConfig,
        "MiniMindForCausalLM": MiniMindForCausalLM,
        "SFTDataset": SFTDataset,
        "pre_processing_chat": pre_processing_chat,
        "post_processing_chat": post_processing_chat,
        "get_lr": get_lr,
        "setup_seed": setup_seed,
    }


def _read_run() -> dict:
    import yaml

    return yaml.safe_load(open(os.path.join(RUN_DIR, "run.yaml"), encoding="utf-8"))


def _build_model(mods, run):
    torch = mods["torch"]
    base = run["base"]
    hp = run["hyperparams"]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    cfg = mods["MiniMindConfig"](
        hidden_size=base.get("hidden_size") or 768,
        num_hidden_layers=base.get("num_hidden_layers") or 8,
        use_moe=bool(base.get("use_moe")),
    )
    model = mods["MiniMindForCausalLM"](cfg)
    from core.paths import expand_home

    weights = torch.load(str(expand_home(base["path"])), map_location="cpu")
    model.load_state_dict(weights, strict=False)
    model = model.to(device)
    return model, cfg, device


def _dataset(mods, run):
    tok_dir = run["base"].get("tokenizer_path") or os.path.join(
        os.environ.get("MINIMIND_STUDIO_REPO", ""), "model"
    )
    from core.paths import expand_home

    tok_dir = str(expand_home(tok_dir))
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(tok_dir)
    # chat.template 显式覆盖：必须与体检时用的是同一套渲染，否则长度判定对不上
    from core.engines.base import apply_chat_template

    apply_chat_template(tokenizer, RUN_DIR)
    path = os.path.join(RUN_DIR, run["dataset"]["file"])
    ds = mods["SFTDataset"](path, tokenizer, max_length=run["hyperparams"]["max_seq_len"])
    return ds, tokenizer


def _unpadded_sample(mods, ds, index: int, seq_len: int) -> tuple[list[int], list[int]]:
    """复刻 ``SFTDataset.__getitem__``，但不 pad 到 ``max_length``。

    渲染与打标仍走上游的 ``create_chat_prompt`` / ``generate_labels``，避免与体检
    （``TokenizerAdapter``）的规则分叉；差别只有「不补齐」这一步。
    """
    sample = ds.samples[index]
    conversations = mods["pre_processing_chat"](sample["conversations"])
    prompt = ds.create_chat_prompt(conversations)
    prompt = mods["post_processing_chat"](prompt)
    ids = ds.tokenizer(prompt).input_ids[:seq_len]
    return ids, ds.generate_labels(ids)


def _encode_bucket(mods, ds, seq_len: int) -> list[tuple[list[int], list[int]]]:
    """一次性编码全量样本（不 pad），丢掉没有可训练目标的样本。"""
    from core.engines.padding import PAD_LABEL

    items: list[tuple[list[int], list[int]]] = []
    for index in range(len(ds)):
        ids, labels = _unpadded_sample(mods, ds, index, seq_len)
        if any(label != PAD_LABEL for label in labels):
            items.append((ids, labels))
    return items


def _vram_mb(torch):
    if not torch.cuda.is_available():
        return 0
    return int(torch.cuda.max_memory_reserved() / (1024 * 1024))


def _suggest_batch(size: int) -> int:
    for candidate in (size // 2, size // 4, 4, 2, 1):
        if 1 <= candidate < size:
            return candidate
    return 1


def _save_partial(save_checkpoint, last_global_step, batches_per_epoch, start_epoch, emit) -> None:
    """异常退出时按「已完成的 global_step」反推出 epoch 内位置并存盘。

    OOM 之后显存是脏的，存盘本身可能再炸一次 —— 所以整段吞掉异常，宁可退回
    epoch 粒度的旧行为，也不能让保存失败盖住真正的报错。
    """
    try:
        epoch = start_epoch + last_global_step // batches_per_epoch
        step_in_epoch = last_global_step % batches_per_epoch
        save_checkpoint(epoch, step_in_epoch)
        emit({"t": "info", "message": f"已保存中断点：epoch {epoch + 1} step {step_in_epoch}"})
    except Exception as exc:  # noqa: BLE001 - 保存失败不能盖住原始错误
        emit({"t": "info", "message": f"中断点保存失败，续训退回 epoch 粒度：{type(exc).__name__}: {exc}"})


def train(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--repo", required=True)
    parser.add_argument("--probe", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--limit-steps", type=int, default=0)
    args = parser.parse_args(argv)

    global RUN_DIR
    RUN_DIR = os.path.abspath(args.run_dir)
    _isolate_stdout()

    run = _read_run()
    hp = run["hyperparams"]
    epochs = int(hp["epochs"])
    bs = int(hp["batch_size"])
    seq_len = int(hp["max_seq_len"])
    seed = int(hp.get("seed", 42))
    accum = int(hp.get("accumulation_steps", 1))
    dtype_name = hp.get("dtype", "float16")
    pad_strategy = str(hp.get("pad_strategy", "fixed"))
    if pad_strategy not in padding.STRATEGIES:
        emit({"t": "error", "code": "PREPARE", "message": f"未知的 pad_strategy: {pad_strategy}"})
        return 2
    bucket = pad_strategy == "bucket"

    try:
        mods = _load_repo(args.repo)
    except Exception as exc:  # noqa: BLE001
        emit({"t": "error", "code": "IMPORT", "message": f"加载 minimind 仓库失败: {exc}"})
        return 2
    torch = mods["torch"]

    try:
        mods["setup_seed"](seed)
        model, cfg, device = _build_model(mods, run)
        ds, tokenizer = _dataset(mods, run)
        items = _encode_bucket(mods, ds, seq_len) if bucket else []
        if bucket and not items:
            emit({"t": "error", "code": "DATA", "message": "所有样本都没有可训练的 assistant 目标"})
            return 2
        n_samples = len(items) if bucket else len(ds)
        pad_id = tokenizer.pad_token_id or 0
        mods["apply_lora"](model, rank=int(hp.get("lora_rank", 16)))

        lora_params = []
        for name, param in model.named_parameters():
            if "lora" in name:
                param.requires_grad = True
                lora_params.append(param)
            else:
                param.requires_grad = False
        total_params = sum(p.numel() for p in model.parameters())
        lora_count = sum(p.numel() for p in lora_params)
        emit(
            {
                "t": "info",
                "message": f"总参数 {total_params / 1e6:.2f}M，LoRA {lora_count / 1e6:.3f}M（{lora_count / total_params * 100:.2f}%）",
                "total_params": total_params,
                "lora_params": lora_count,
            }
        )

        device_type = "cuda" if "cuda" in device else "cpu"
        dtype = torch.bfloat16 if dtype_name == "bfloat16" else torch.float16
        autocast_ctx = (
            __import__("contextlib").nullcontext()
            if device_type == "cpu"
            else torch.cuda.amp.autocast(dtype=dtype)
        )
        scaler = torch.cuda.amp.GradScaler(enabled=(dtype_name == "float16" and device_type == "cuda"))
        optimizer = torch.optim.AdamW(lora_params, lr=float(hp["learning_rate"]))
        start_epoch, start_step = 0, 0
        resume_path = os.path.join(RUN_DIR, "resume.pth")
        if args.resume and os.path.exists(resume_path):
            state = torch.load(resume_path, map_location="cpu")
            lora_state = {k: v for k, v in state["model"].items() if ".lora." in k}
            model.load_state_dict(lora_state, strict=False)
            optimizer.load_state_dict(state["optimizer"])
            if state.get("scaler"):
                scaler.load_state_dict(state["scaler"])
            start_epoch = int(state.get("epoch", 0))
            start_step = int(state.get("step", 0))
            emit({"t": "info", "message": f"从 epoch {start_epoch + 1} step {start_step} 续训"})

        batches_per_epoch = max(1, math.ceil(n_samples / bs))
        total_steps = batches_per_epoch * epochs
        emit(
            {
                "t": "stage",
                "stage": "probe" if args.probe else "training",
                "total_steps": total_steps,
                "epochs": epochs,
                "batch_size": bs,
                "max_seq_len": seq_len,
                "pad_strategy": pad_strategy,
                "rows": n_samples,
                "device": device,
            }
        )
    except torch.cuda.OutOfMemoryError as exc:  # type: ignore[attr-defined]
        emit({"t": "error", "code": "OOM", "message": f"初始化时显存不足: {exc}"})
        return 3
    except Exception as exc:  # noqa: BLE001
        emit({"t": "error", "code": "PREPARE", "message": f"{type(exc).__name__}: {exc}"})
        return 2

    model.train()
    step_time = 0.0
    last_loss = 0.0
    last_global_step = 0
    started = time.time()

    def save_checkpoint(epoch: int, step_in_epoch: int) -> None:
        """落 resume.pth。``step_in_epoch`` 是**本 epoch 内已完成的 batch 数**。

        epoch 结束时存 ``epoch+1 / 0``；epoch 进行中出异常时存 ``epoch / 已完成数``，
        这样重启才不用把整个起始 epoch 重烧一遍。
        """
        state = {
            "model": {k: v.cpu().half() for k, v in model.state_dict().items() if ".lora." in k},
            "optimizer": optimizer.state_dict(),
            "scaler": scaler.state_dict() if scaler.is_enabled() else None,
            "epoch": epoch,
            "step": step_in_epoch,
            "epochs": epochs,
            "batch_size": bs,
            "max_seq_len": seq_len,
        }
        torch.save(state, os.path.join(RUN_DIR, "resume.pth"))

    def run_epoch(epoch: int, skip_batches: int) -> int | None:
        nonlocal step_time, last_loss, last_global_step
        mods["setup_seed"](seed + epoch)
        indices = torch.randperm(n_samples).tolist()
        if bucket:
            # bucket：先按长度分组，再打乱批次的顺序，避免每步都是同一批样本
            batches = padding.group_batches(indices, [len(item[0]) for item in items], bs)
            batches = [batches[i] for i in torch.randperm(len(batches)).tolist()]
        else:
            batches = [indices[i : i + bs] for i in range(0, len(indices), bs)]
        batches = batches[skip_batches:]
        for local, batch_indices in enumerate(batches, start=1):
            if args.limit_steps and (epoch * batches_per_epoch + local) > args.limit_steps:
                return None
            global_step = epoch * batches_per_epoch + local
            if bucket:
                rows_ids, rows_labels = padding.pad_batch(
                    [items[i] for i in batch_indices],
                    pad_strategy,
                    seq_len,
                    pad_id,
                    multiple=padding.BUCKET_MULTIPLE,
                )
                input_ids = torch.tensor(rows_ids, dtype=torch.long, device=device)
                labels = torch.tensor(rows_labels, dtype=torch.long, device=device)
            else:
                tensors = [ds[i] for i in batch_indices]
                input_ids = torch.stack([t[0] for t in tensors]).to(device)
                labels = torch.stack([t[1] for t in tensors]).to(device)
            lr = mods["get_lr"](global_step, total_steps, float(hp["learning_rate"]))
            for group in optimizer.param_groups:
                group["lr"] = lr

            t0 = time.time()
            with autocast_ctx:
                out = model(input_ids, labels=labels)
                loss = out.loss + (out.aux_loss if out.aux_loss is not None else 0.0)
                loss = loss / accum
            scaler.scale(loss).backward()
            if global_step % accum == 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(lora_params, float(hp.get("grad_clip", 1.0)))
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)

            step_time = time.time() - t0
            last_loss = float(loss.item()) * accum
            if args.probe:
                peak = _vram_mb(torch)
                total_vram = int(torch.cuda.get_device_properties(0).total_memory / (1024 * 1024)) if torch.cuda.is_available() else 0
                ratio = peak / total_vram if total_vram else 0
                emit(
                    {
                        "t": "probe",
                        "ok": ratio < 0.9,
                        "peak_vram_mb": peak,
                        "total_vram_mb": total_vram,
                        "ratio": round(ratio, 3),
                        "suggested": {"batch_size": _suggest_batch(bs)} if ratio >= 0.9 else {},
                    }
                )
                return None

            if global_step % max(1, int(hp.get("log_interval", 1))) == 0 or local == len(batches):
                remaining = total_steps - global_step
                emit(
                    {
                        "t": "step",
                        "step": global_step,
                        "total_steps": total_steps,
                        "epoch": epoch + 1,
                        "loss": round(float(loss.item()) * accum, 5),
                        "lr": lr,
                        "sec_per_step": round(step_time, 3),
                        "eta_s": int(step_time * remaining),
                        "gpu_mem_mb": _vram_mb(torch),
                    }
                )
            del input_ids, labels, out, loss
            last_global_step = global_step
        return len(batches)

    try:
        for epoch in range(start_epoch, epochs):
            skip = start_step if epoch == start_epoch else 0
            done = run_epoch(epoch, skip)
            if done is None:
                break
            if args.probe:
                break
            lora_path = os.path.join(RUN_DIR, "lora.pth")
            mods["save_lora"](model, lora_path)
            save_checkpoint(epoch + 1, 0)
            emit({"t": "epoch", "epoch": epoch + 1, "epochs": epochs, "loss": round(last_loss, 5)})
        if not args.probe:
            emit(
                {
                    "t": "done",
                    "stage": "training",
                    "artifacts": ["lora.pth", "resume.pth"],
                    "elapsed_s": round(time.time() - started, 1),
                    "peak_vram_mb": _vram_mb(torch),
                }
            )
        return 0
    except torch.cuda.OutOfMemoryError as exc:  # type: ignore[attr-defined]
        _save_partial(save_checkpoint, last_global_step, batches_per_epoch, start_epoch, emit)
        emit(
            {
                "t": "error",
                "code": "OOM",
                "message": f"CUDA out of memory: {exc}",
                "suggested": {"batch_size": _suggest_batch(bs)},
            }
        )
        return 3
    except KeyboardInterrupt:
        _save_partial(save_checkpoint, last_global_step, batches_per_epoch, start_epoch, emit)
        emit({"t": "error", "code": "INTERRUPTED", "message": "收到中断信号"})
        return 130
    except Exception as exc:  # noqa: BLE001
        _save_partial(save_checkpoint, last_global_step, batches_per_epoch, start_epoch, emit)
        emit({"t": "error", "code": "TRAIN", "message": f"{type(exc).__name__}: {exc}"})
        return 1


if __name__ == "__main__":
    sys.exit(train())
