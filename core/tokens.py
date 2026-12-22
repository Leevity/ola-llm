"""tokenizer 的单一来源与「渲染长度实算」。

体检里的长度判定必须和训练时 ``SFTDataset`` 使用同一套渲染与打标规则，否则体检通过、
训练仍然把 assistant 段截掉。这里逐字复刻上游的两段逻辑：

1. ``SFTDataset.create_chat_prompt``：``apply_chat_template(..., tools=tools, add_generation_prompt=False)``；
2. ``SFTDataset.generate_labels``：用 ``{bos_token}assistant\\n`` 定位起点、
   ``{eos_token}\\n`` 定位终点，超长时切片，因此目标可能被整段截掉。

tokenizer 只在这里加载，任何模块（体检 / 构建 / 评测）都从这里取，并记录文件 sha256。
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .data import normalize_conversations, tools_of


def _tokenizer_files(tokenizer_dir: Path) -> list[Path]:
    names = ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "vocab.json")
    return [tokenizer_dir / n for n in names if (tokenizer_dir / n).exists()]


def _canonical_bytes(path: Path) -> bytes:
    """JSON 按语义规范化后再哈希，其余文件按原始字节。

    这些文件都是 JSON，而不同来源写出的缩进/键序不同——仓库里就躺着两份这样的
    ``tokenizer.json``（``minimind/model`` 482KB / ``models/minimind-3`` 451KB）：
    词表逐 id 相同、真实文本编码结果逐条相同，只有序列化格式不同。按字节哈希会把
    它们判成「两个 tokenizer」，进而误 block 体检、误判需要重训。
    """
    raw = path.read_bytes()
    if path.suffix != ".json":
        return raw
    try:
        return json.dumps(
            json.loads(raw), sort_keys=True, ensure_ascii=False, separators=(",", ":")
        ).encode("utf-8")
    except (json.JSONDecodeError, UnicodeDecodeError):
        return raw


def tokenizer_fingerprint(tokenizer_dir: Path) -> str:
    """tokenizer 目录下相关文件内容的组合 sha256（JSON 按语义规范化）。"""
    h = hashlib.sha256()
    for path in sorted(_tokenizer_files(Path(tokenizer_dir))):
        h.update(path.name.encode())
        h.update(_canonical_bytes(path))
    return h.hexdigest()


@dataclass
class Measure:
    tokens: int = 0
    target_tokens: int = 0
    target_chars: int = 0
    truncated: bool = False
    rendered: str = ""
    extra: dict[str, Any] = field(default_factory=dict)


class TokenizerAdapter:
    """包装 HF tokenizer，复刻 SFTDataset 的渲染与打标。"""

    def __init__(self, tokenizer, source: str, fingerprint: str = ""):
        self.tk = tokenizer
        self.source = source
        self.fingerprint = fingerprint or tokenizer_fingerprint(Path(source))
        self._wrap_width = 0
        self._wrap_sha = ""
        bos = f"{tokenizer.bos_token}assistant\n"
        eos = f"{tokenizer.eos_token}\n"
        self.bos_id = tokenizer(bos, add_special_tokens=False).input_ids
        self.eos_id = tokenizer(eos, add_special_tokens=False).input_ids

    # -- 构造 -------------------------------------------------------------- #
    @classmethod
    def from_dir(cls, path: str | Path) -> "TokenizerAdapter":
        from transformers import AutoTokenizer

        p = Path(path)
        tk = AutoTokenizer.from_pretrained(str(p))
        return cls(tk, str(p))

    def set_chat_template(self, template: str | None) -> None:
        if template:
            self.tk.chat_template = template
            self._wrap_sha = hashlib.sha256(template.encode()).hexdigest()

    @property
    def name(self) -> str:
        return self.tk.name_or_path

    # -- 渲染 -------------------------------------------------------------- #
    def render(
        self,
        conversations: list[dict],
        *,
        tools: list[dict] | None = None,
        add_generation_prompt: bool = False,
        open_thinking: bool = False,
    ) -> str:
        messages = normalize_conversations(conversations)
        kwargs: dict[str, Any] = {
            "tokenize": False,
            "add_generation_prompt": add_generation_prompt,
            "tools": tools,
        }
        if add_generation_prompt:
            kwargs["open_thinking"] = open_thinking
        return self.tk.apply_chat_template(messages, **kwargs)

    def encode(self, text: str) -> list[int]:
        return self.tk(text).input_ids

    def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
        return self.tk.decode(ids, skip_special_tokens=skip_special_tokens)

    def label_span(self, input_ids: list[int], max_length: int) -> tuple[int, int]:
        """返回最后一个 assistant 目标段的 ``[start, end)``（已按 max_length 截断）。

        与 SFTDataset.generate_labels 一致：循环找 bos_id…eos_id，取最后一次命中。
        """
        start = end = 0
        i = 0
        n = len(input_ids)
        while i < n:
            if input_ids[i : i + len(self.bos_id)] == self.bos_id:
                s = i + len(self.bos_id)
                e = s
                while e < n:
                    if input_ids[e : e + len(self.eos_id)] == self.eos_id:
                        break
                    e += 1
                start, end = s, min(e + len(self.eos_id), max_length)
                i = e + len(self.eos_id) if e < n else n
            else:
                i += 1
        return start, end

    def template_label_span(
        self,
        conversations: list[dict],
        tools: list[dict] | None,
        input_ids: list[int],
        max_length: int,
    ) -> tuple[int, int]:
        """按「最后一条 assistant 之前渲染 + add_generation_prompt」求目标起点。

        兼容不依赖 ``{bos_token}assistant\\n`` 的模板（Qwen ChatML / Gemma / Llama3 等）。
        前缀与完整渲染不完全对齐时返回 ``(0, 0)``，由调用方保留原判定。
        """
        messages = normalize_conversations(conversations)
        last_asst = next(
            (i for i in range(len(messages) - 1, -1, -1) if messages[i].get("role") == "assistant"),
            -1,
        )
        if last_asst <= 0:
            return 0, 0
        prefix = self.encode(
            self.render(messages[:last_asst], tools=tools, add_generation_prompt=True)
        )
        if not (0 < len(prefix) < len(input_ids)) or input_ids[: len(prefix)] != prefix:
            return 0, 0
        start = len(prefix)
        end = start
        n = len(input_ids)
        while end < n and input_ids[end : end + len(self.eos_id)] != self.eos_id:
            end += 1
        if end < n:
            end = min(end + len(self.eos_id), max_length)
        return start, end

    def measure(self, conversations: list[dict], max_length: int) -> Measure:
        tools = tools_of(conversations)
        rendered = self.render(conversations, tools=tools)
        ids = self.encode(rendered)[:max_length]
        start, end = self.label_span(ids, max_length)
        if end <= start:
            start, end = self.template_label_span(conversations, tools, ids, max_length)
        target_ids = [t for t in ids[start:end] if t not in (self.tk.pad_token_id,)]
        untruncated_len = len(self.encode(rendered))
        return Measure(
            tokens=untruncated_len,
            target_tokens=len([t for t in ids[start:end]]) if end > start else 0,
            target_chars=len(self.decode(target_ids)) if target_ids else 0,
            truncated=untruncated_len > max_length,
            rendered=rendered,
            extra={"start": start, "end": end, "target_ids": len(target_ids)},
        )

    # -- 与训练/评测共用的 tools 渲染 -------------------------------------- #
    def render_for_generation(
        self,
        conversations: list[dict],
        *,
        tools: list[dict] | None = None,
        open_thinking: bool = False,
    ) -> str:
        """只保留 system+user 并加生成提示，供评测/推理使用。"""
        msgs = [
            m
            for m in normalize_conversations(conversations)
            if m.get("role") in ("system", "user")
        ]
        return self.render(
            msgs,
            tools=tools if tools is not None else tools_of(conversations),
            add_generation_prompt=True,
            open_thinking=open_thinking,
        )


def required_length(tokens_max: int, ratio: float = 0.9) -> int:
    """满足 ``required_len = ceil(tokens_max * 1.1) <= max_seq_len`` 的最小上限。"""
    return math.ceil(tokens_max * 1.1)


def suggested_max_seq_len(tokens_max: int, ratio: float = 0.9) -> int:
    """留出余量的建议上限：让 ``tokens_max / max_seq_len <= ratio`` 成立。"""
    if tokens_max <= 0:
        return 0
    return int(math.ceil(tokens_max / max(ratio, 0.1) / 10.0) * 10)


def json_sha(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, ensure_ascii=False, sort_keys=True).encode()
    ).hexdigest()
