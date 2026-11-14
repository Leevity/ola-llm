"""GGUF 转换入口：给「自训练词表」补一次 pre-tokenizer 声明。

为什么要包一层
--------------
``convert_hf_to_gguf.py`` 里的 ``get_vocab_base_pre()`` 会拿一句测试文本编码出的
token id 序列做 sha256，再拿这个哈希去查一张「已知模型指纹表」，查不到就
``NotImplementedError: BPE pre-tokenizer was not recognized``。MiniMind 的 6400
词表是自己训的，永远不可能出现在那张表里——这不是模型坏了，是上游只收录了公开模型。

指纹的唯一用途是反推「该用哪套预分词正则」。这件事我们可以直接从 tokenizer.json
读出来，不需要猜：MiniMind 的 ``pre_tokenizer`` 是
``ByteLevel(use_regex=True)``，用的就是 GPT-2 的

    's|'t|'re|'ve|'m|'ll|'d| ?\\p{L}+| ?\\p{N}+| ?[^\\s\\p{L}\\p{N}]+|\\s+(?!\\S)|\\s+

与 llama.cpp 的 ``gpt-2`` preset 逐字相同（已用 regex 复算切分边界，中文/emoji/
英文缩写/多空白全部一致）。所以这里**只替换「查表」这一步**，其余转换逻辑一律走
官方脚本，不做任何权重层面的改动。

用法与官方脚本一致::

    python tools/gguf_convert.py <model_dir> --outfile out.gguf --outtype f16

需要 ``MINIMIND_STUDIO_LLAMA_CPP`` 指向 llama.cpp 仓库根目录。
"""

from __future__ import annotations

import importlib.util
import json
import os
import sys
from pathlib import Path

# tokenizer.json 的 pre_tokenizer 结构 → llama.cpp 的 tokenizer.ggml.pre 名称
GPT2_PATTERN_HINT = "\\p{L}+"


def detect_pre(model_dir: Path) -> str:
    """按 tokenizer.json 的 pre_tokenizer 结构判断该声明哪套正则。"""
    path = model_dir / "tokenizer.json"
    if not path.exists():
        raise SystemExit(f"[gguf] 找不到 {path}，无法判断 pre-tokenizer")
    data = json.loads(path.read_text(encoding="utf-8"))
    pre = data.get("pre_tokenizer") or {}

    def walk(node: dict) -> str | None:
        kind = node.get("type")
        if kind == "ByteLevel":
            # use_regex=False 时 HF 不做正则切分，llama.cpp 也没有对应的「不分词」模式
            return "gpt-2" if node.get("use_regex", True) else None
        if kind == "Sequence":
            for child in node.get("pretokenizers") or []:
                found = walk(child)
                if found:
                    return found
            return None
        if kind == "Split":
            pattern = json.dumps(node.get("pattern") or {}, ensure_ascii=False)
            # Qwen2 系的切分正则显式区分 Han 字符
            return "qwen2" if ("Han" in pattern or "han" in pattern) else None
        return None

    found = walk(pre)
    if not found:
        raise SystemExit(
            f"[gguf] 无法从 tokenizer.json 推断 pre-tokenizer（结构 {json.dumps(pre, ensure_ascii=False)[:200]}）。"
            "请用 MINIMIND_STUDIO_GGUF_PRETOKENIZER 显式指定名称。"
        )
    return found


def _llama_root() -> Path:
    root = os.environ.get("MINIMIND_STUDIO_LLAMA_CPP") or ""
    if not root:
        raise SystemExit("[gguf] 未设置 MINIMIND_STUDIO_LLAMA_CPP（llama.cpp 仓库根目录）")
    path = Path(root)
    if not (path / "convert_hf_to_gguf.py").exists():
        raise SystemExit(f"[gguf] {path} 下没有 convert_hf_to_gguf.py")
    return path


def _patch_pretokenizer(model_dir: Path) -> None:
    """把「查指纹表」换成「读 tokenizer.json」，其余行为不动。

    不写死类名：不同版本的 llama.cpp 把这个方法放在 ``TextModel`` / ``ModelBase`` /
    ``Model`` 上，直接按「谁在自己的 ``__dict__`` 里定义了它」去找，最稳。
    """
    from conversion import base as cbase

    targets = [
        obj
        for obj in vars(cbase).values()
        if isinstance(obj, type) and "get_vocab_base_pre" in obj.__dict__
    ]
    if not targets:
        raise SystemExit(
            f"[gguf] 在 {cbase.__file__} 里找不到 get_vocab_base_pre，llama.cpp 版本可能已变更"
        )
    forced = os.environ.get("MINIMIND_STUDIO_GGUF_PRETOKENIZER") or None

    def make(original):
        def patched(self, tokenizer):
            try:
                return original(self, tokenizer)
            except NotImplementedError:
                if os.environ.get("MINIMIND_STUDIO_GGUF_STRICT") == "1":
                    raise
                pre = forced or detect_pre(model_dir)
                print(
                    f"[gguf] 词表指纹未被 llama.cpp 收录，按 tokenizer.json 声明 pre-tokenizer={pre!r}",
                    file=sys.stderr,
                )
                return pre

        return patched

    for cls in targets:
        cls.get_vocab_base_pre = make(cls.__dict__["get_vocab_base_pre"])


def main() -> int:
    argv = sys.argv[1:]
    if not argv:
        print(__doc__)
        return 2
    model_dir = Path(argv[0]).expanduser().resolve()
    if not model_dir.is_dir():
        raise SystemExit(f"[gguf] 模型目录不存在：{model_dir}")

    root = _llama_root()
    # 官方脚本自己只把 gguf-py 加进 sys.path，`from conversion import ...` 依赖根目录在路径里
    for entry in (str(root), str(root / "gguf-py")):
        if entry not in sys.path:
            sys.path.insert(0, entry)

    _patch_pretokenizer(model_dir)

    spec = importlib.util.spec_from_file_location(
        "convert_hf_to_gguf", root / "convert_hf_to_gguf.py"
    )
    if spec is None or spec.loader is None:
        raise SystemExit("[gguf] 无法加载 convert_hf_to_gguf.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    sys.argv = [str(root / "convert_hf_to_gguf.py"), *argv]
    return module.main() or 0


if __name__ == "__main__":
    raise SystemExit(main())
