"""工具契约推导：类型推断、required 阈值、冲突、catalog 不一致。"""

from __future__ import annotations

from core.schema import build_schema, catalog_mismatches, derive_schema, describe, summary

from .fixtures import TOOLS, make_row


def _rows():
    return [
        make_row("读取 a.ts", "file_read", {"path": "a.ts"}),
        make_row("读取 b.py", "file_read", {"path": "b.py"}),
        make_row("看看 README", "file_read", {"path": "README.md", "encoding": "utf-8"}),
        make_row("列出 src", "file_list", {"path": "src"}),
        make_row("执行 ls", "run_shell", {"command": "ls", "timeout": 30}),
        make_row("执行 pwd", "run_shell", {"command": "pwd", "timeout": 10}),
        make_row("今天天气", "unknown", {}),
    ]


def test_derive_keys_types_and_required():
    derived = derive_schema(TOOLS, _rows())

    read = derived["file_read"]
    assert read["samples"] == 3
    assert read["keys"] == ["encoding", "path"]
    assert read["properties"]["path"]["type"] == "string"
    # path 三条都有 → required；encoding 只有一条（1/3）→ 非必需
    assert read["required"] == ["path"]
    assert read["hasParameters"] is False

    shell = derived["run_shell"]
    assert shell["properties"]["timeout"]["type"] == "number"
    assert shell["required"] == ["command", "timeout"]


def test_type_conflict_is_flagged():
    rows = [
        make_row("读取 a", "file_read", {"path": "a.ts"}),
        make_row("读取 1", "file_read", {"path": 1}),
    ]
    derived = derive_schema(TOOLS, rows)
    conflicts = derived["file_read"]["conflicts"]
    assert conflicts and conflicts[0]["key"] == "path"
    assert set(conflicts[0]["types"]) == {"string", "number"}
    assert derived["file_read"]["properties"]["path"]["types"]


def test_enum_candidates_only_for_small_string_sets():
    rows = [make_row(f"跑 {cmd}", "run_shell", {"command": cmd}) for cmd in ("ls", "ls", "pwd")]
    derived = derive_schema(TOOLS, rows)
    assert derived["run_shell"]["enums"]["command"] == ["ls", "pwd"]

    many = [make_row(f"跑 {i}", "run_shell", {"command": f"c{i}"}) for i in range(20)]
    derived_many = derive_schema(TOOLS, many)
    assert "command" not in derived_many["run_shell"]["enums"]


def test_build_schema_and_describe():
    derived = derive_schema(TOOLS, _rows())
    schema = build_schema("file_read", derived)
    assert schema["type"] == "object"
    assert schema["required"] == ["path"]
    assert "path" in schema["properties"]

    text = describe(derived)
    assert '"file_read"' in text
    assert "encoding" in text
    # unknown 没有观测到参数，不该出现在片段里
    assert '"unknown"' not in text


def test_summary_counts():
    derived = derive_schema(TOOLS, _rows())
    stats = summary(derived)
    assert stats["tools"] == len(TOOLS)
    assert stats["missingParameters"] == len(TOOLS)
    assert stats["withObservedParams"] == 3


def test_catalog_mismatches():
    derived = derive_schema(TOOLS, _rows())
    mismatches = catalog_mismatches(derived, {"file_read": {"path"}, "run_shell": {"command", "cwd"}})
    by_tool = {m["tool"]: m for m in mismatches}
    assert by_tool["file_read"]["undeclared"] == ["encoding"]
    assert by_tool["run_shell"]["unobserved"] == ["cwd"]


def test_check_schema_warns_only(tmp_path, monkeypatch):
    from core.check.checks.schema import check_schema
    from core.check.context import CheckContext
    from core.tokens import TokenizerAdapter

    from .fixtures.fake_tokenizer import make_adapter
    from .fixtures import make_task

    monkeypatch.setenv("MINIMIND_STUDIO_HOME", str(tmp_path / "home"))
    from core import paths

    paths.ensure_layout()
    task = make_task(tmp_path)
    rows = _rows()
    adapter = make_adapter()
    ctx = CheckContext(
        task=task,
        rows=rows,
        tokenizer=adapter,
        max_seq_len=4000,
        measures=[adapter.measure(r["conversations"], 4000) for r in rows],
    )
    results = check_schema(ctx)
    assert results
    # 完整契约已存档 → 精简 tools 表是 64M 预算下的设计选择，不该再告警
    assert any(r.id == "schema.parameters" and r.level == "pass" for r in results)

    # 存档丢失且数据里有带参样本 → 必须阻断，不能再静默放行
    monkeypatch.setattr(paths, "REPO_ROOT", tmp_path / "no-contract")
    blocked = check_schema(ctx)
    assert any(r.id == "schema.parameters" and r.level == "block" for r in blocked)
