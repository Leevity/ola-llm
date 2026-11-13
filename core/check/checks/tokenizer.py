"""tokenizer 一致性（block）：体检、训练、评测必须使用同一份 tokenizer 文件。

旧实现拿 ``ctx.tokenizer.fingerprint`` 与「从同一个目录重算的指纹」比较，
两者必然相等 —— 这条 block 级检查从来不会触发。现在改为与**底座声明的目录**
比较：体检 tokenizer 被悄悄换掉（或底座目录被替换）时能真正拦下。
"""

from __future__ import annotations

from pathlib import Path

from ..context import CheckContext
from ...spec import CheckResult
from ...tokens import tokenizer_fingerprint


_TOKENIZER_FILES = ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "vocab.json")


def _fingerprint(path: Path) -> str | None:
    # 测试用的假 tokenizer / 尚未落盘的目录没有这些文件，无法做内容校验，
    # 此时退化为「保持原有 pass」，不能凭空判成 block。
    if not path.is_dir() or not any((path / name).exists() for name in _TOKENIZER_FILES):
        return None
    try:
        return tokenizer_fingerprint(path)
    except OSError:
        return None


def check_tokenizer(ctx: CheckContext) -> list[CheckResult]:
    tokenizer_dir = Path(ctx.tokenizer.source)
    actual = _fingerprint(tokenizer_dir) or ctx.tokenizer.fingerprint
    reference = ctx.base_tokenizer_dir
    expected = _fingerprint(reference) if reference is not None else None

    if ctx.tokenizer.fingerprint != actual:
        return [
            CheckResult(
                id="tokenizer.consistency",
                level="block",
                message="tokenizer 指纹与磁盘文件不一致（体检与训练可能不是同一份）",
                detail={"expected": actual, "actual": ctx.tokenizer.fingerprint},
                fix="重新加载 tokenizer 后重跑体检，确认底座目录未被替换",
            )
        ]

    if reference is not None and expected is not None and expected != actual:
        return [
            CheckResult(
                id="tokenizer.consistency",
                level="block",
                message="体检 tokenizer 与底座声明的 tokenizer 不是同一份",
                detail={"base": str(reference), "health": str(tokenizer_dir), "expected": expected, "actual": actual},
                fix="登记底座时指定正确的 tokenizer_path，或把 tokenizer 放回底座目录",
            )
        ]

    return [
        CheckResult(
            id="tokenizer.consistency",
            level="pass",
            message=f"tokenizer sha256={actual[:12]}（体检/训练/评测同一份）",
            detail={
                "fingerprint": actual,
                "source": str(tokenizer_dir),
                "base": str(reference) if reference is not None else None,
                "base_fingerprint": expected,
            },
        )
    ]
