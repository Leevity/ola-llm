"""S1 端到端验证：导入历史数据 → 体检 → 打印门禁结果。

用 ``python tools/verify_s1.py`` 跑；不写进正式产品路径。
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from core import bootstrap, tasks  # noqa: E402
from core.check import run_checks  # noqa: E402
from core.data import read_jsonl  # noqa: E402
from core.tokens import TokenizerAdapter  # noqa: E402

# 全部走仓库内资产 / 环境变量，不再依赖某台机器的 D:\llm
LEGACY = ROOT / "legacy" / "data" / "sft_router_v2.jsonl"
TOKENIZER = Path(
    os.environ.get("MINIMIND_STUDIO_TOKENIZER")
    or os.environ.get("MINIMIND_STUDIO_HF_BASE")
    or (ROOT.parent / "models" / "minimind-3")
)


def main() -> int:
    summary = bootstrap.import_legacy(LEGACY, tokenizer_dir=TOKENIZER, overwrite_template=True)
    print(json.dumps(summary, ensure_ascii=False, indent=2))

    task = tasks.get(bootstrap.DEFAULT_TASK_ID)
    tokenizer = TokenizerAdapter.from_dir(TOKENIZER)
    rows = read_jsonl(task.dir() / "dataset.jsonl")

    for seq_len in (1200, 2900):
        report = run_checks(
            task, rows, tokenizer, max_seq_len=seq_len, dataset_path=task.dir() / "dataset.jsonl"
        )
        print(
            f"\n=== max_seq_len={seq_len} → verdict={report.verdict} "
            f"tokens_max={report.tokens_max} suggested={report.suggested_max_seq_len} ==="
        )
        for check in report.checks:
            print(f"  [{check.level:5s}] {check.id:22s} {check.message}")
        if seq_len == 1200:
            assert report.verdict == "block", "1200 必须 block"
            assert any(c.id == "length.target" and c.level == "block" for c in report.checks)
        else:
            assert report.verdict in ("warn", "pass"), "2900 不应 block"
            assert any(c.id in {"coverage.params", "coverage.param_names"} for c in report.checks)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
