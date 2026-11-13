"""测试用的假 tokenizer：不加载 transformers，但保持 ChatML 渲染与打标语义。

每个字符映射成一个 token id，于是「长度」「截断」都能精确控制。
"""

from __future__ import annotations

import json
from types import SimpleNamespace

TOOLS_BLOCK = (
    "# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
    "You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n"
)


class FakeTokenizer:
    bos_token = "<|im_start|>"
    eos_token = "<|im_end|>"
    bos_token_id = 1
    eos_token_id = 2
    pad_token_id = 0
    pad_token = "<|endoftext|>"
    name_or_path = "fake"
    chat_template = None

    def __init__(self, chars_per_token: int = 1):
        self.chars_per_token = max(1, chars_per_token)
        self._rev: dict[int, str] = {}

    # -- 基础 -------------------------------------------------------------- #
    def _encode(self, text: str) -> list[int]:
        ids = []
        for index in range(0, len(text), self.chars_per_token):
            chunk = text[index : index + self.chars_per_token]
            token = 10 + (hash(chunk) % 4000)
            self._rev[token] = chunk
            ids.append(token)
        return ids

    def __call__(self, text, add_special_tokens=False, **kwargs):
        return SimpleNamespace(input_ids=self._encode(text))

    def encode(self, text, add_special_tokens=False, **kwargs):
        return self._encode(text)

    def decode(self, ids, skip_special_tokens=False):
        return "".join(self._rev.get(i, f"<{i}>") for i in ids)

    # -- 模板 -------------------------------------------------------------- #
    def apply_chat_template(
        self,
        messages,
        tokenize=False,
        add_generation_prompt=False,
        tools=None,
        open_thinking=False,
        **kwargs,
    ):
        text = self.render(messages, tools=tools, add_generation_prompt=add_generation_prompt)
        return self._encode(text) if tokenize else text

    def render(self, messages, tools=None, add_generation_prompt=False) -> str:
        parts: list[str] = []
        if tools:
            parts.append("<|im_start|>system\n")
            if messages and messages[0].get("role") == "system":
                parts.append(str(messages[0].get("content", "")) + "\n\n")
            parts.append(TOOLS_BLOCK)
            for tool in tools:
                parts.append("\n" + json.dumps(tool, ensure_ascii=False) + "\n")
            parts.append(
                "\n</tools>\n\nFor each function call, return a json object with function name "
                "and arguments within <tool_call></tool_call> XML tags:\n<tool_call>\n"
                '{"name": <function-name>, "arguments": <args-json-object>}\n</tool_call><|im_end|>\n'
            )
            start = 1 if messages and messages[0].get("role") == "system" else 0
            for message in messages[start:]:
                parts.append(self._message(message))
        else:
            for message in messages:
                parts.append(self._message(message))
        if add_generation_prompt:
            parts.append("<|im_start|>assistant\n<think>\n\n</think>\n\n")
        return "".join(parts)

    def _message(self, message: dict) -> str:
        role = message.get("role")
        content = message.get("content") or ""
        if role == "assistant":
            text = f"<|im_start|>assistant\n<think>\n\n</think>\n\n{content}"
            calls = message.get("tool_calls") or []
            for call in calls:
                fn = call.get("function", call)
                args = fn.get("arguments") or {}
                if isinstance(args, str):
                    args = json.loads(args)
                text += (
                    '\n<tool_call>\n{"name": "'
                    + str(fn.get("name"))
                    + '", "arguments": '
                    + json.dumps(args, ensure_ascii=False)
                    + "}\n</tool_call>"
                )
            return text + "<|im_end|>\n"
        return f"<|im_start|>{role}\n{content}<|im_end|>\n"


def make_adapter(chars_per_token: int = 1):
    from core.tokens import TokenizerAdapter

    return TokenizerAdapter(FakeTokenizer(chars_per_token), source="fake", fingerprint="fake")
