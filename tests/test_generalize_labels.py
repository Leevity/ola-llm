"""泛化集的标签必须与题面自洽。

catalog 里同时存在 `往下滚动页面` 与 `往下滚动页面（direction：main）` 这类
「短样例是长样例前缀」的组合。按「第一个子串命中」取参数会把长样例的标签错配成
短样例的参数，于是题面写着 main、标签却是 down：模型照题面答，反而被判错。
实测这类陷阱题占泛化集需抽参样本的 20.6%，把 param_exact 从 0.38 压到 0.25。
"""

from __future__ import annotations

from core.build.generalize import _arguments_for, _candidates, hint_conflicts
from core.build.template import Example, Intent


def _intent() -> Intent:
    return Intent(
        name="browser_scroll",
        examples=[
            Example(text="往下滚动页面", arguments={"direction": "down"}),
            Example(text="往下滚动页面（direction：main）", arguments={"direction": "main"}),
        ],
    )


def test_longest_example_wins():
    """含长样例原文的新说法，必须沿用长样例自己的参数。"""
    intent = _intent()
    text = "辛苦稍后往下滚动页面（direction：main）吧"
    assert _arguments_for(intent, text) == {"direction": "main"}


def test_short_example_still_matches_when_alone():
    intent = _intent()
    assert _arguments_for(intent, "劳驾往下滚动页面一下") == {"direction": "down"}


def test_unknown_text_falls_back_to_first_example():
    intent = _intent()
    assert _arguments_for(intent, "完全没出现过的说法") == {"direction": "down"}


def test_no_examples_gives_empty_args():
    assert _arguments_for(Intent(name="x"), "随便什么") == {}


def test_hint_conflicts_detects_contradiction():
    assert hint_conflicts("往下滚动页面（direction：up）", {"direction": "down"})
    assert hint_conflicts("往下滚动页面（direction：up）", {"direction": "up"}) == []
    # 标签里没有这个键时不算矛盾（模型/标签都没提它）
    assert hint_conflicts("往下滚动页面（direction：up）", {}) == []
    # 数组值按字面比较
    assert hint_conflicts("列出目录（ignore：['dist']）", {"ignore": "['dist']"}) == []


def test_candidates_keep_the_example_verbatim():
    texts = _candidates("往下滚动页面（direction：main）")
    assert any("往下滚动页面（direction：main）" in t for t in texts)
    # 前后缀与模板集不重叠（模板只有「请/帮我…」这几种）
    assert all(t.startswith(("麻烦", "帮忙", "辛苦", "想请你", "可以帮我", "劳驾", "往下"))
               or "，" in t for t in texts)
