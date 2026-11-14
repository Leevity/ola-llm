"""tokenizer 指纹必须对「序列化格式」不敏感。

仓库自带两份 6400 词表：`minimind/model/tokenizer.json`（482KB）与
`models/minimind-3/tokenizer.json`（451KB）。按字节比会被判成两个 tokenizer，
于是同一份词表会误 block 体检（tokenizer.consistency）、误判需要重训。
"""

from __future__ import annotations

import json

import pytest

from core import tokens


def _write(dir_path, name: str, payload: dict, indent: int | None) -> None:
    dir_path.mkdir(parents=True, exist_ok=True)
    (dir_path / name).write_text(
        json.dumps(payload, ensure_ascii=False, indent=indent, sort_keys=False), encoding="utf-8"
    )


def test_fingerprint_ignores_whitespace_and_key_order(tmp_path):
    payload = {"model": {"type": "BPE", "vocab": {"a": 0, "打开": 1}}, "added_tokens": []}
    compact = tmp_path / "compact"
    pretty = tmp_path / "pretty"
    _write(compact, "tokenizer.json", payload, indent=None)
    _write(pretty, "tokenizer.json", payload, indent=4)

    # 前提：字节确实不同，否则这条测试没有意义
    assert (compact / "tokenizer.json").read_bytes() != (pretty / "tokenizer.json").read_bytes()
    assert tokens.tokenizer_fingerprint(compact) == tokens.tokenizer_fingerprint(pretty)


def test_fingerprint_still_catches_a_real_vocab_change(tmp_path):
    a = tmp_path / "a"
    b = tmp_path / "b"
    _write(a, "tokenizer.json", {"model": {"vocab": {"a": 0, "b": 1}}}, indent=2)
    _write(b, "tokenizer.json", {"model": {"vocab": {"a": 0, "b": 2}}}, indent=2)
    assert tokens.tokenizer_fingerprint(a) != tokens.tokenizer_fingerprint(b)


def test_fingerprint_covers_extra_files(tmp_path):
    base = {"model": {"vocab": {"a": 0}}}
    a = tmp_path / "a"
    b = tmp_path / "b"
    _write(a, "tokenizer.json", base, indent=2)
    _write(b, "tokenizer.json", base, indent=2)
    _write(b, "tokenizer_config.json", {"chat_template": "x"}, indent=2)
    assert tokens.tokenizer_fingerprint(a) != tokens.tokenizer_fingerprint(b)


def test_fingerprint_tolerates_broken_json(tmp_path):
    """非 JSON 或坏 JSON 退回原始字节，不能让体检因为解析失败而崩。"""
    broken = tmp_path / "broken"
    broken.mkdir()
    (broken / "tokenizer.json").write_text("{not json", encoding="utf-8")
    assert tokens.tokenizer_fingerprint(broken) == tokens.tokenizer_fingerprint(broken)


@pytest.mark.skipif(
    not (__import__("pathlib").Path(r"D:\llm\models\minimind-3\tokenizer.json").exists()),
    reason="只有本机同时存在两份 minimind 词表时才能做真样本回归",
)
def test_repo_tokenizers_share_vocab_but_differ_in_config():
    """真样本回归：词表逐 id 相同（只差序列化格式），但 tokenizer_config 不同。

    上游 `minimind/model/tokenizer.json` 是 482KB 美化格式，`models/minimind-3/` 里
    是 451KB 规范化格式；把 JSON 规范化后二者字节相同 ⇒ 指纹必须一致。而
    `tokenizer_config.json` 里前者内嵌 chat_template、后者为 null，这条差异是真的，
    指纹不同才是正确结果。
    """
    from pathlib import Path

    a = Path(r"D:\llm\minimind\model")
    b = Path(r"D:\llm\models\minimind-3")

    ja = json.loads((a / "tokenizer.json").read_bytes())
    jb = json.loads((b / "tokenizer.json").read_bytes())
    assert tokens._canonical_bytes(a / "tokenizer.json") == tokens._canonical_bytes(b / "tokenizer.json")
    assert ja["model"]["vocab"] == jb["model"]["vocab"]

    # 配置层确实不同（chat_template 只在一侧），所以目录级指纹不同
    assert tokens.tokenizer_fingerprint(a) != tokens.tokenizer_fingerprint(b)
