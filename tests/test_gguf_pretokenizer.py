"""导出侧的 tokenizer 选择与 GGUF pre-tokenizer 推断。

两个都是「静默出错」型缺陷，只能靠测试钉住：

1. merged 目录的 tokenizer 一度取自「HF 架构模板目录」，而它与底座权重配对的
   tokenizer 并不是同一份（482KB vs 451KB，同样 6400 词表但内容不同）——
   导出物会认字不一样，而且 llama.cpp 直接拒转。
2. MiniMind 是自训练 6400 词表，llama.cpp 的指纹表里必然没有它，官方
   convert_hf_to_gguf.py 会抛 NotImplementedError，需要按 tokenizer.json 声明。
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

from core.engines.convert.export_runner import _tokenizer_dir

ROOT = Path(__file__).resolve().parents[1]


def _load_tool():
    spec = importlib.util.spec_from_file_location("gguf_convert", ROOT / "tools" / "gguf_convert.py")
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


gguf_convert = _load_tool()


def _mk_tokenizer_dir(base: Path, name: str, payload: dict | None = None) -> Path:
    d = base / name
    d.mkdir(parents=True, exist_ok=True)
    (d / "tokenizer.json").write_text(json.dumps(payload or {"model": {}}), encoding="utf-8")
    return d


# --------------------------------------------------------------------------- #
# tokenizer 目录选择
# --------------------------------------------------------------------------- #
def test_prefers_base_tokenizer_over_hf_template(tmp_path):
    """底座配套 tokenizer 必须胜过架构模板目录里的那份。"""
    base_tok = _mk_tokenizer_dir(tmp_path, "upstream_model")
    hf_dir = _mk_tokenizer_dir(tmp_path, "hf_template")
    run = {"base": {"tokenizer_path": str(base_tok)}}

    assert Path(_tokenizer_dir(run, str(hf_dir))) == base_tok


def test_env_override_wins(tmp_path, monkeypatch):
    override = _mk_tokenizer_dir(tmp_path, "override")
    base_tok = _mk_tokenizer_dir(tmp_path, "upstream_model")
    hf_dir = _mk_tokenizer_dir(tmp_path, "hf_template")
    monkeypatch.setenv("MINIMIND_STUDIO_EXPORT_TOKENIZER", str(override))

    assert Path(_tokenizer_dir({"base": {"tokenizer_path": str(base_tok)}}, str(hf_dir))) == override


def test_falls_back_to_hf_dir_when_base_missing(tmp_path):
    hf_dir = _mk_tokenizer_dir(tmp_path, "hf_template")
    assert Path(_tokenizer_dir({"base": {}}, str(hf_dir))) == hf_dir


def test_skips_base_dir_without_tokenizer_json(tmp_path):
    empty = tmp_path / "empty_base"
    empty.mkdir()
    hf_dir = _mk_tokenizer_dir(tmp_path, "hf_template")
    run = {"base": {"tokenizer_path": str(empty)}}

    assert Path(_tokenizer_dir(run, str(hf_dir))) == hf_dir


# --------------------------------------------------------------------------- #
# pre-tokenizer 推断
# --------------------------------------------------------------------------- #
def _detect(tmp_path, payload: dict) -> str:
    d = _mk_tokenizer_dir(tmp_path, "m", payload)
    return gguf_convert.detect_pre(d)


def test_bytelevel_regex_maps_to_gpt2(tmp_path):
    pre = {"type": "ByteLevel", "add_prefix_space": False, "use_regex": True}
    assert _detect(tmp_path, {"pre_tokenizer": pre}) == "gpt-2"


def test_bytelevel_without_regex_is_rejected(tmp_path):
    pre = {"type": "ByteLevel", "add_prefix_space": False, "use_regex": False}
    with pytest.raises(SystemExit):
        _detect(tmp_path, {"pre_tokenizer": pre})


def test_sequence_with_han_split_maps_to_qwen2(tmp_path):
    pre = {
        "type": "Sequence",
        "pretokenizers": [
            {"type": "Split", "pattern": {"Regex": "[\\p{Han}]+"}, "behavior": "Isolated"},
            {"type": "ByteLevel"},
        ],
    }
    assert _detect(tmp_path, {"pre_tokenizer": pre}) == "qwen2"


def test_unknown_structure_raises_with_hint(tmp_path):
    with pytest.raises(SystemExit) as exc:
        _detect(tmp_path, {"pre_tokenizer": {"type": "Whitespace"}})
    assert "MINIMIND_STUDIO_GGUF_PRETOKENIZER" in str(exc.value)


def test_missing_tokenizer_json_raises(tmp_path):
    d = tmp_path / "m"
    d.mkdir()
    with pytest.raises(SystemExit):
        gguf_convert.detect_pre(d)
