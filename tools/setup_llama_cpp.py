"""一键准备 llama.cpp 的 HF→GGUF 转换环境（只写 HOME，不动仓库与上游）。

MiniMind Studio 的 ``gguf`` / ``ollama`` 导出需要 llama.cpp 仓库里的
``convert_hf_to_gguf.py``。本脚本做三件事：

1. 浅克隆 llama.cpp 到 ``~/.minimind-studio/llama.cpp``（可用 ``--dest`` 改）；
2. 复用仓库自带的 ``gguf-py``（通过 PYTHONPATH 注入，不额外 pip install）；
3. 把路径写进 ``config.yaml`` 的 ``llama_cpp_dir``，并做一次自检。

``llama-quantize`` 是可选的 C++ 二进制，需要自行编译；没有它也能产出 f16 GGUF。

用法::

    python tools/setup_llama_cpp.py            # 准备 + 写配置
    python tools/setup_llama_cpp.py --check    # 只检查，不联网、不写文件
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from core import paths  # noqa: E402
from core.config import StudioConfig, load as load_config  # noqa: E402
from core.spec import dump_yaml  # noqa: E402

UPSTREAM = "https://github.com/ggml-org/llama.cpp"
CONVERTER = "convert_hf_to_gguf.py"


def _default_dest() -> Path:
    return paths.home() / "llama.cpp"


def check(dest: Path | None = None) -> tuple[Path | None, list[str]]:
    """返回 (可用仓库根目录或 None, 诊断信息)。"""
    notes: list[str] = []
    # --check 不该创建 config.yaml：没有配置时用类默认值做只读探测
    config = load_config() if paths.config_path().exists() else StudioConfig()
    found = config.llama_cpp_convert_script()
    if found:
        notes.append(f"已配置：{found}")
        return found.parent, notes
    candidates = [dest, _default_dest(), paths.REPO_ROOT.parent / "llama.cpp"]
    for candidate in candidates:
        if candidate and (candidate / CONVERTER).exists():
            notes.append(f"发现未登记的仓库：{candidate / CONVERTER}")
            return candidate, notes
    notes.append(f"未找到 {CONVERTER}；运行 python tools/setup_llama_cpp.py 准备")
    return None, notes


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dest", default="")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    dest = Path(args.dest) if args.dest else _default_dest()

    found, notes = check(dest)
    for note in notes:
        print(note)
    if args.check:
        return 0 if found else 1
    if found:
        root = found
    else:
        dest.parent.mkdir(parents=True, exist_ok=True)
        print(f"克隆 {UPSTREAM} → {dest}（浅克隆）…", flush=True)
        proc = subprocess.run(
            ["git", "clone", "--depth", "1", UPSTREAM, str(dest)],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        if proc.returncode != 0:
            print(f"克隆失败: {(proc.stderr or proc.stdout)[-800:]}")
            print("可手动 clone 后把路径写进 config.yaml → llama_cpp_dir")
            return 1
        root = dest

    converter = root / CONVERTER
    if not converter.exists():
        print(f"缺少 {converter}")
        return 1
    gguf_py = root / "gguf-py"
    print(f"converter : {converter}")
    print(f"gguf-py   : {gguf_py if gguf_py.exists() else '（仓库未自带，需 pip install gguf）'}")

    cfg_path = paths.config_path()
    raw = load_config().model_dump()
    raw["llama_cpp_dir"] = str(root)
    dump_yaml(raw, cfg_path)
    print(f"已写入 {cfg_path} → llama_cpp_dir: {root}")

    ok = load_config().llama_cpp_convert_script()
    print(f"自检: {'通过' if ok else '失败'}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
