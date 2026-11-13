import json

import pytest

from core.check import build_stats, run_checks
from core.data import read_jsonl
from core.build.writer import merge_rows

from .fixtures import CATALOG, TOOLS, make_row, make_task
from .fixtures.fake_tokenizer import FakeTokenizer, make_adapter


@pytest.fixture()
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("MINIMIND_STUDIO_HOME", str(tmp_path / "home"))
    from core import paths

    paths.ensure_layout()
    return tmp_path / "home"


def _dataset(tmp_path, rows):
    path = tmp_path / "dataset.jsonl"
    path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
    return path


def test_length_target_blocked_when_assistant_is_cut(home, tmp_path):
    task = make_task(home)
    rows = [
        make_row("读取 src/main.ts 的内容", "file_read", {"path": "src/main.ts"}),
        make_row("列出 src 目录", "file_list", {"path": "src"}),
    ]
    adapter = make_adapter()
    dataset = _dataset(tmp_path, rows)

    blocked = run_checks(task, rows, adapter, max_seq_len=80, dataset_path=dataset)
    assert blocked.verdict == "block"
    check = next(c for c in blocked.checks if c.id == "length.target")
    assert check.level == "block"
    assert check.count == len(rows)
    assert check.detail["suggested_max_seq_len"] >= blocked.tokens_max

    ok = run_checks(task, rows, adapter, max_seq_len=blocked.suggested_max_seq_len, dataset_path=dataset)
    assert next(c for c in ok.checks if c.id == "length.target").level == "pass"
    assert next(c for c in ok.checks if c.id == "length.budget").level == "pass"


def test_conflict_duplicate_detected(home, tmp_path):
    task = make_task(home)
    rows = [
        make_row("打开 src 目录", "file_list", {"path": "src"}),
        make_row("打开 src 目录", "file_list", {}),
        make_row("打开 src 目录", "run_shell", {"command": "ls"}),
    ]
    report = run_checks(task, rows, make_adapter(), max_seq_len=4000)
    conflict = next(c for c in report.checks if c.id == "conflict.duplicate")
    assert conflict.level == "block"
    assert conflict.count == 1
    assert len(conflict.samples[0]["labels"]) == 3


def test_conflict_merge_keeps_richest_arguments():
    rows = [
        make_row("列出 src", "file_list", {}),
        make_row("列出 src", "file_list", {"path": "src"}),
        make_row("列出 src 目录", "file_list", {"path": "src"}),
    ]
    merged, dropped = merge_rows(rows)
    assert len(merged) == 2
    assert dropped == 1
    labels = {
        json.dumps(
            r["conversations"][-1]["tool_calls"][0]["function"]["arguments"], ensure_ascii=False
        )
        for r in merged
    }
    assert '{"path": "src"}' in labels


def test_param_coverage_uses_required_params(home):
    task = make_task(home)
    from core import tasks

    tasks.update(
        task.id,
        {
            "id": task.id,
            "files": {
                "system": "sys",
                "tools": json.dumps(TOOLS, ensure_ascii=False),
                "catalog": CATALOG,
            },
        },
    )
    task = tasks.get(task.id)
    rows = [
        make_row("读取 a.ts", "file_read", {"path": "a.ts"}),
        make_row("看看 b.ts", "file_read", {}),
        make_row("列出 src", "file_list", {}),
        make_row("执行 git status", "run_shell", {"command": "git status"}),
        make_row("今天天气如何", "unknown", {}),
    ]
    report = run_checks(task, rows, make_adapter(), max_seq_len=4000)
    check = next(c for c in report.checks if c.id == "coverage.params")
    assert check.detail["needed"] == 4  # unknown 不算
    assert check.detail["complete"] == 2
    assert check.detail["ratio"] == 0.5
    assert check.level == "pass"


def test_intent_coverage_and_balance_warnings(home):
    task = make_task(home)
    rows = [make_row(f"读取 f{i}.ts", "file_read", {"path": f"f{i}.ts"}) for i in range(10)]
    rows.append(make_row("列出 src", "file_list", {"path": "src"}))
    report = run_checks(task, rows, make_adapter(), max_seq_len=4000)
    coverage = next(c for c in report.checks if c.id == "coverage.intent")
    assert coverage.level == "warn"
    assert "run_shell" in coverage.detail["missing"] or "thin" in coverage.detail
    balance = next(c for c in report.checks if c.id == "balance.ratio")
    assert balance.level == "warn"


def test_parse_rejects_tool_outside_contract(home):
    task = make_task(home)
    rows = [
        make_row("读取 a", "file_read", {"path": "a"}),
        make_row("删掉一切", "rm_rf", {}),
    ]
    report = run_checks(task, rows, make_adapter(), max_seq_len=4000)
    assert any(c.id == "parse.tool" and c.level == "block" for c in report.checks)


def test_build_stats_matches_health(home):
    task = make_task(home)
    rows = [
        make_row("读取 a.ts", "file_read", {"path": "a.ts"}),
        make_row("列出 src", "file_list", {}),
    ]
    stats = build_stats(task, rows, make_adapter())
    assert stats["rows"] == 2
    assert stats["per_intent"] == {"file_read": 1, "file_list": 1}
    assert stats["with_args"] == 1


def test_param_name_coverage_flags_rare_keys(home):
    task = make_task(home)
    rows = [
        make_row("读取 a.ts", "file_read", {"path": "a.ts"}),
        make_row("列出 src", "file_list", {}),
    ]
    report = run_checks(task, rows, make_adapter(), max_seq_len=4000)
    check = next(c for c in report.checks if c.id == "coverage.param_names")
    assert check.level == "warn"
    assert check.detail["min"] < 10
    assert "调超参无法弥补" in check.fix


def test_tokenizer_consistency_detects_mismatched_base(home, tmp_path):
    """旧检查自己跟自己比恒 pass；换掉底座目录后必须真的 block。"""
    from core.tokens import TokenizerAdapter, tokenizer_fingerprint

    a, b = tmp_path / "tokA", tmp_path / "tokB"
    a.mkdir()
    b.mkdir()
    (a / "tokenizer.json").write_text('{"version": 1}', encoding="utf-8")
    (b / "tokenizer.json").write_text('{"version": 2}', encoding="utf-8")

    adapter = TokenizerAdapter(FakeTokenizer(), source=str(a), fingerprint=tokenizer_fingerprint(a))
    task = make_task(home)
    rows = [
        make_row("读取 a.ts", "file_read", {"path": "a.ts"}),
        make_row("列出 src", "file_list", {}),
    ]

    mismatched = run_checks(task, rows, adapter, max_seq_len=4000, base_tokenizer_dir=b)
    assert next(c for c in mismatched.checks if c.id == "tokenizer.consistency").level == "block"

    matched = run_checks(task, rows, adapter, max_seq_len=4000, base_tokenizer_dir=a)
    assert next(c for c in matched.checks if c.id == "tokenizer.consistency").level == "pass"

    # 假 tokenizer / 没落盘的目录不能凭空判成 block
    assert next(c for c in run_checks(task, rows, make_adapter(), max_seq_len=4000).checks
                if c.id == "tokenizer.consistency").level == "pass"
