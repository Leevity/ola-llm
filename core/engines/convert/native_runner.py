"""``transformers`` 目录 → minimind 原生 ``.pth`` 的子进程入口。

放子进程的原因和服务里其它重活一样：加载权重会用几百 MB 到几 GB 内存，
失败时也不该把脏状态（sys.modules 里半初始化的 torch）留在服务进程里。

    python -m core.engines.convert.native_runner \
        --source D:/models/minimind-3 --target ~/exports/native/x.pth \
        --hidden-size 768 --layers 8 [--use-moe]

成功输出一行 JSON（``{"t":"result", ...}``），失败输出 ``{"t":"error", ...}``。
"""

from __future__ import annotations

import argparse
import json
import os
import sys

EVENT_OUT = None


def emit(obj: dict) -> None:
    """结果走独立 fd，避免被上游库的 print 混进事件流。"""
    global EVENT_OUT
    if EVENT_OUT is None:
        EVENT_OUT = os.fdopen(os.dup(1), "w", encoding="utf-8", buffering=1)
        os.dup2(2, 1)
        sys.stdout = sys.stderr
    EVENT_OUT.write(json.dumps(obj, ensure_ascii=False) + "\n")
    EVENT_OUT.flush()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="native-runner")
    parser.add_argument("--source", required=True)
    parser.add_argument("--target", required=True)
    parser.add_argument("--hidden-size", type=int, default=768)
    parser.add_argument("--layers", type=int, default=8)
    parser.add_argument("--use-moe", action="store_true")
    args = parser.parse_args(argv)

    emit({"t": "log", "line": f"convert {args.source} → {args.target}"})
    try:
        from .hf_to_native import convert

        result = convert(
            args.source,
            args.target,
            hidden_size=args.hidden_size,
            num_hidden_layers=args.layers,
            use_moe=args.use_moe,
        )
    except Exception as exc:  # noqa: BLE001 - 失败也要给服务端一个结构化结果
        emit({"t": "error", "code": "CONVERT", "message": f"{type(exc).__name__}: {exc}"})
        return 1
    emit({"t": "result", **result})
    return 0


if __name__ == "__main__":
    sys.exit(main())
