"""体检上下文：所有检查项共享的只读视图。"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from ..data import target_call, target_label, user_text
from ..spec import TaskSpec
from ..tokens import Measure, TokenizerAdapter

MAX_SAMPLES = 5


@dataclass
class CheckContext:
    task: TaskSpec
    rows: list[dict]
    tokenizer: TokenizerAdapter
    max_seq_len: int
    dataset_path: Path | None = None
    dataset_sha256: str = ""
    measures: list[Measure] = field(default_factory=list)

    def labels(self) -> list[str | None]:
        return [target_label(r["conversations"]) for r in self.rows]

    def calls(self) -> list[dict | None]:
        return [target_call(r["conversations"]) for r in self.rows]

    def text_at(self, index: int, limit: int = 80) -> str:
        return user_text(self.rows[index]["conversations"])[:limit]


def row_tools(row: dict) -> list[dict] | None:
    conv = row.get("conversations") or []
    sys_msg = conv[0] if conv else {}
    tools = sys_msg.get("tools") if isinstance(sys_msg, dict) else None
    if isinstance(tools, str):
        try:
            tools = json.loads(tools)
        except json.JSONDecodeError:
            return None
    return tools if isinstance(tools, list) else None
