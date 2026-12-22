"""hf_peft_runner 标签切分测试：覆盖 ChatML(Qwen)、Gemma/FunctionGemma、Llama3。"""

from __future__ import annotations

from core.engines.hf_peft_runner import _encode_sample


class _TemplateTokenizer:
    """最小可测 tokenizer：按字符编码，精确验证前缀切分与回退路径。"""

    def __init__(self, style: str, *, break_prefix: bool = False):
        self.style = style
        self.break_prefix = break_prefix

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return [ord(ch) for ch in text]

    def decode(self, ids: list[int]) -> str:
        return "".join(chr(i) for i in ids)

    def _render_msg(self, msg: dict) -> str:
        role = msg["role"]
        content = msg.get("content") or ""
        if self.style == "chatml":
            return f"<|im_start|>{role}\n{content}<|im_end|>\n"
        if self.style == "gemma":
            gemma_role = "model" if role == "assistant" else role
            return f"<start_of_turn>{gemma_role}\n{content}<end_of_turn>\n"
        if self.style == "llama3":
            return f"<|start_header_id|>{role}<|end_header_id|>\n\n{content}<|eot_id|>"
        raise ValueError(self.style)

    def _gen_prompt(self) -> str:
        if self.style == "chatml":
            return "<|im_start|>assistant\n"
        if self.style == "gemma":
            return "<start_of_turn>model\n"
        if self.style == "llama3":
            return "<|start_header_id|>assistant<|end_header_id|>\n\n"
        raise ValueError(self.style)

    def apply_chat_template(self, messages, tokenize=True, add_generation_prompt=False, tools=None):
        text = "".join(self._render_msg(m) for m in messages)
        if add_generation_prompt:
            if self.break_prefix:
                text = "MISMATCH" + text
            text += self._gen_prompt()
        return self.encode(text) if tokenize else text


SAMPLE_ROW = {
    "conversations": [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "read README.md"},
        {"role": "assistant", "content": '{"name":"file_read","arguments":{"path":"README.md"}}'},
    ]
}


def test_encode_sample_supports_chatml_gemma_and_llama3():
    for style in ("chatml", "gemma", "llama3"):
        tok = _TemplateTokenizer(style)
        ids, labels = _encode_sample(tok, SAMPLE_ROW, max_len=512)
        assert len(ids) == len(labels)
        target_ids = [x for x in labels if x != -100]
        decoded = tok.decode(target_ids)
        assert '{"name":"file_read","arguments":{"path":"README.md"}}' in decoded
        assert "read README.md" not in decoded


def test_encode_sample_fallback_markers_work_when_prefix_differs():
    for style in ("chatml", "gemma", "llama3"):
        tok = _TemplateTokenizer(style, break_prefix=True)
        ids, labels = _encode_sample(tok, SAMPLE_ROW, max_len=512)
        target_ids = [x for x in labels if x != -100]
        decoded = tok.decode(target_ids)
        assert '{"name":"file_read","arguments":{"path":"README.md"}}' in decoded
        assert "read README.md" not in decoded
