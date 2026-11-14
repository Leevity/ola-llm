"""评测解码参数：贪心路径不能把 temperature=0 透传给上游 generate。

上游 ``MiniMindForCausalLM.generate`` 无条件 ``logits / temperature``，
``temperature=0`` 会把 fp16 logits 除成 ±inf / nan，argmax 结果变成垃圾
（实测全部样本第一 token 都是 ``<|im_end|>``，准确率恒为 0）。这组测试锁死该回归。
"""

from __future__ import annotations

from types import SimpleNamespace

from core.engines.minimind_eval_runner import _gen_kwargs

TOK = SimpleNamespace(pad_token_id=0, eos_token_id=2)


def _call(**kw):
    base = dict(max_new=96, temperature=0.0, top_p=0.95, top_k=50, tokenizer=TOK)
    base.update(kw)
    return _gen_kwargs(**base)


def test_greedy_never_passes_zero_temperature():
    kw = _call()
    assert kw["do_sample"] is False
    # 关键断言：给上游的 temperature 必须是非零的恒等值
    assert kw["temperature"] == 1.0


def test_greedy_disables_truncation():
    kw = _call()
    assert kw["top_k"] == 0
    assert kw["top_p"] == 1.0


def test_negative_temperature_treated_as_greedy():
    kw = _call(temperature=-1.0)
    assert kw["do_sample"] is False
    assert kw["temperature"] == 1.0


def test_sampling_keeps_user_params():
    kw = _call(temperature=0.7, top_p=0.9, top_k=40)
    assert kw["do_sample"] is True
    assert kw["temperature"] == 0.7
    assert (kw["top_p"], kw["top_k"]) == (0.9, 40)


def test_pad_zero_is_preserved():
    """pad_token_id=0 是真 id，不能被 `or` 兜底成 eos。"""
    assert _call()["pad_token_id"] == 0


def test_pad_falls_back_only_when_none():
    tok = SimpleNamespace(pad_token_id=None, eos_token_id=7)
    kw = _gen_kwargs(max_new=8, temperature=0.0, top_p=1.0, top_k=0, tokenizer=tok)
    assert kw["pad_token_id"] == 7


def test_max_new_propagates():
    assert _call(max_new=256)["max_new_tokens"] == 256
