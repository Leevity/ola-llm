"""transformers 目录 → minimind 原生 ``.pth``。

依据：minimind-3 的 HF 权重与 ``MiniMindForCausalLM`` 的键名完全对齐（上游
``scripts/convert_hf_to_torch_router.py`` 已验证），因此不需要键名映射，
只做「加载 → strict=False 校验 → 保存半精度 state_dict」。
"""

from __future__ import annotations

import json
from pathlib import Path

from ...paths import expand_home
from ...spec import sha256_file


def convert(
    source: str | Path,
    target: str | Path,
    *,
    hidden_size: int = 768,
    num_hidden_layers: int = 8,
    use_moe: bool = False,
) -> dict:
    import torch
    from transformers import AutoModelForCausalLM

    source = expand_home(source)
    target = Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)

    hf_model = AutoModelForCausalLM.from_pretrained(str(source), trust_remote_code=True)
    state = hf_model.state_dict()

    import sys

    repo = Path(source)  # 只为拿到 config；模型类来自 minimind 仓库
    from ...config import load as load_config

    config = load_config()
    mm_repo = config.repo_path()
    if str(mm_repo) not in sys.path:
        sys.path.insert(0, str(mm_repo))
    from model.model_minimind import MiniMindConfig, MiniMindForCausalLM

    cfg = MiniMindConfig(
        hidden_size=hidden_size, num_hidden_layers=num_hidden_layers, use_moe=use_moe
    )
    native_model = MiniMindForCausalLM(cfg)
    missing, unexpected = native_model.load_state_dict(state, strict=False)
    if missing:
        raise RuntimeError(f"键名未对齐，缺少 {len(missing)} 个: {list(missing)[:5]}")

    native_state = native_model.state_dict()
    torch.save({k: v.cpu().half() for k, v in native_state.items()}, target)
    return {
        "path": str(target),
        "bytes": target.stat().st_size,
        "sha256": sha256_file(target),
        "unexpectedKeys": len(unexpected),
        "paramsM": round(sum(p.numel() for p in native_model.parameters()) / 1e6, 3),
    }
