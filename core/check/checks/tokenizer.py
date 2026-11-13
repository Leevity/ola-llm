"""tokenizer 一致性（block）：体检、训练、评测必须使用同一份 tokenizer 文件。"""

from __future__ import annotations

from pathlib import Path

from ..context import CheckContext
from ...spec import CheckResult
from ...tokens import tokenizer_fingerprint


def check_tokenizer(ctx: CheckContext) -> list[CheckResult]:
    tokenizer_dir = Path(ctx.tokenizer.source)
    expected = tokenizer_fingerprint(tokenizer_dir)
    if ctx.tokenizer.fingerprint == expected:
        return [
            CheckResult(
                id="tokenizer.consistency",
                level="pass",
                message=f"tokenizer sha256={expected[:12]}（体检/训练/评测同一份）",
                detail={"fingerprint": expected, "source": str(tokenizer_dir)},
            )
        ]
    return [
        CheckResult(
            id="tokenizer.consistency",
            level="block",
            message="tokenizer 指纹与磁盘文件不一致（体检与训练可能不是同一份）",
            detail={"expected": expected, "actual": ctx.tokenizer.fingerprint},
            fix="重新加载 tokenizer 后重跑体检，确认底座目录未被替换",
        )
    ]
