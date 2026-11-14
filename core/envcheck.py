"""依赖检测与安装引导。缺什么就报什么，并给出可直接复制的命令。"""

from __future__ import annotations

import importlib.util
import sys

from .config import StudioConfig
from .gpu import detect

TORCH_CMD = (
    "pip install torch --index-url https://download.pytorch.org/whl/cu126"
)
BASE_CMD = "pip install transformers datasets safetensors numpy"
PEFT_CMD = "pip install peft accelerate"
PUBLISH_CMD = "pip install huggingface_hub modelscope"
SERVER_CMD = "pip install fastapi 'uvicorn[standard]' pydantic pyyaml sse-starlette"

GROUPS = {
    "core": "服务与核心",
    "train-minimind": "训练（MiniMind）",
    "train-hf": "训练（HF + peft）",
    "publish": "发布",
    "gguf": "GGUF 导出",
}


def _has(module: str) -> bool:
    return importlib.util.find_spec(module) is not None


def check(config: StudioConfig | None = None, force: bool = False) -> dict:
    config = config or StudioConfig()
    env = detect(force=force)
    items: list[dict] = []

    def add(
        item_id: str,
        group: str,
        ok: bool,
        level: str,
        message: str,
        command: str | None = None,
        url: str | None = None,
    ) -> None:
        items.append(
            {
                "id": item_id,
                "group": group,
                "ok": bool(ok),
                "level": "pass" if ok else level,
                "message": message,
                "command": None if ok else command,
                "url": None if ok else url,
            }
        )

    py_ok = sys.version_info >= (3, 10)
    add("python", "core", py_ok, "block", f"Python {env.python}", url="https://www.python.org/downloads/")
    add("fastapi", "core", _has("fastapi") and _has("uvicorn"), "block", "FastAPI + uvicorn", SERVER_CMD)
    add("yaml", "core", _has("yaml"), "block", "pyyaml", "pip install pyyaml")
    add("sse", "core", _has("sse_starlette"), "warn", "sse-starlette", "pip install sse-starlette")

    cuda_ok = bool(env.torch) and env.device == "cuda"
    add(
        "torch",
        "train-minimind",
        bool(env.torch),
        "block",
        f"torch {env.torch or '未安装'}",
        TORCH_CMD,
        "https://pytorch.org/get-started/locally/",
    )
    add(
        "cuda",
        "train-minimind",
        cuda_ok,
        "warn",
        f"CUDA {'可用 (' + str(env.cuda) + ')' if cuda_ok else '不可用：训练会退回 CPU，速度极慢'}",
        TORCH_CMD,
    )
    add(
        "transformers",
        "train-minimind",
        _has("transformers") and _has("datasets") and _has("safetensors"),
        "block",
        f"transformers {env.transformers or '未安装'} / datasets / safetensors",
        BASE_CMD,
    )
    add("numpy", "train-minimind", _has("numpy"), "warn", "numpy", "pip install numpy")

    add("peft", "train-hf", _has("peft"), "warn", "peft（仅 HF 引擎需要）", PEFT_CMD)
    add("accelerate", "train-hf", _has("accelerate"), "warn", "accelerate（仅 HF 引擎需要）", PEFT_CMD)

    add("huggingface_hub", "publish", _has("huggingface_hub"), "warn", "huggingface_hub", PUBLISH_CMD)
    add("modelscope", "publish", _has("modelscope"), "warn", "modelscope", PUBLISH_CMD)

    repo = config.repo_path()
    add("minimind_repo", "train-minimind", repo.exists(), "block", f"minimind 仓库 {repo}", url="https://github.com/jingyaogong/minimind")
    add(
        "minimind_tokenizer",
        "train-minimind",
        (repo / "model" / "tokenizer.json").exists(),
        "block",
        "minimind tokenizer（model/tokenizer.json）",
    )

    script = config.llama_cpp_convert_script()
    add(
        "llama_cpp",
        "gguf",
        script is not None,
        "warn",
        f"llama.cpp 转换脚本 {'已找到' if script else '未配置（GGUF 导出会不可用）'}",
        url="https://github.com/ggerganov/llama.cpp",
    )

    # LLM 合成只是可选的数据来源，不可用不该 block；但要在环境页说清楚「为什么按钮没反应」
    from .llm import ENV_ENDPOINT, ENV_MODEL, list_models, resolve_config

    llm_cfg = resolve_config().model_copy(update={"timeout_s": 2.0})
    try:
        models = list_models(llm_cfg, force=force)
        add(
            "llm_endpoint",
            "data-generation",
            bool(models),
            "warn",
            f"LLM 合成端点 {llm_cfg.endpoint}（{len(models)} 个模型：{', '.join(models[:3])}）",
            command=f"用 {ENV_ENDPOINT} / {ENV_MODEL} 指向已加载模型的服务",
        )
    except RuntimeError as exc:
        add(
            "llm_endpoint",
            "data-generation",
            False,
            "warn",
            f"LLM 合成不可用：{exc}",
            command=f"启动 OpenAI 兼容服务，或设置 {ENV_ENDPOINT}",
        )

    disk_ok = (env.disk_free_gb or 0) >= 20
    add("disk", "core", disk_ok, "warn", f"磁盘可用 {env.disk_free_gb} GB（建议 ≥ 20 GB）")
    vram_ok = (env.vram_total_mb or 0) >= 6144
    add(
        "vram",
        "core",
        vram_ok,
        "warn",
        f"显存 {env.vram_total_mb or 0} MB（建议 ≥ 6 GB）"
        + (f"，当前空闲 {env.vram_free_mb} MB" if env.vram_free_mb else ""),
    )

    blocking = [i for i in items if not i["ok"] and i["level"] == "block"]
    groups: dict[str, dict] = {}
    for item in items:
        g = groups.setdefault(
            item["group"],
            {
                "id": item["group"],
                "label": GROUPS.get(item["group"], item["group"]),
                "ok": True,
                "warn": False,
                "items": [],
            },
        )
        g["items"].append(item)
        if not item["ok"] and item["level"] == "block":
            g["ok"] = False
        elif not item["ok"]:
            g["warn"] = True
    return {
        "env": env.to_dict(),
        "items": items,
        "groups": list(groups.values()),
        "can_train": not blocking,
        "blocking": [i["id"] for i in blocking],
    }
