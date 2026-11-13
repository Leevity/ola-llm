"""minimind 原生底座 + LoRA 的加载，评测与推理共用一份实现。

评测 runner 与 playground（``infer_runner``）都要做同一件事：建结构 → 载底座 →
``apply_lora`` → 载 ``lora.pth`` → ``eval()``。之前这段写在 eval runner 里，
复制一份到 infer runner 就是两份会漂移的代码，所以抽到这里。
"""

from __future__ import annotations

import os
from typing import Any


class ModelLoadError(RuntimeError):
    """加载失败（缺 lora、权重为空等），调用方负责翻成 ``{"t": "error"}``。"""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code
        self.message = message


def resolve_tokenizer_dir(run: dict, repo: str) -> str:
    from core.paths import expand_home

    raw = (run.get("base") or {}).get("tokenizer_path") or os.path.join(repo, "model")
    return str(expand_home(raw))


def build_base_model(mods: dict, run: dict) -> tuple[Any, str]:
    """按 run 的底座信息建结构并载入原生权重，返回 ``(model, device)``。"""
    torch = mods["torch"]
    base = run["base"]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    cfg = mods["MiniMindConfig"](
        hidden_size=base.get("hidden_size") or 768,
        num_hidden_layers=base.get("num_hidden_layers") or 8,
        use_moe=bool(base.get("use_moe")),
    )
    model = mods["MiniMindForCausalLM"](cfg)
    from core.paths import expand_home

    state = torch.load(str(expand_home(base["path"])), map_location="cpu")
    model.load_state_dict(state, strict=False)
    return model.to(device), device


def load_lora_model(mods: dict, run: dict, run_dir: str) -> tuple[Any, Any, str, str]:
    """返回 ``(model, tokenizer, device, tokenizer_dir)``；失败抛 :class:`ModelLoadError`。"""
    torch = mods["torch"]
    from transformers import AutoTokenizer

    lora_path = os.path.join(run_dir, "lora.pth")
    if not os.path.exists(lora_path):
        raise ModelLoadError("NO_LORA", "缺少 lora.pth，无法加载微调权重")

    model, device = build_base_model(mods, run)
    mods["apply_lora"](model, rank=int((run.get("hyperparams") or {}).get("lora_rank", 16)))
    lora_state = torch.load(lora_path, map_location=device)
    if not lora_state:
        raise ModelLoadError("LORA_EMPTY", "lora.pth 为空")
    model.load_state_dict(lora_state, strict=False)
    model.half().eval()

    tokenizer_dir = resolve_tokenizer_dir(run, os.environ.get("MINIMIND_STUDIO_REPO", ""))
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_dir)
    return model, tokenizer, device, tokenizer_dir
