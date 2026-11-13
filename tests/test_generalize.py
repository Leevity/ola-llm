"""泛化集生成：与训练集/留出集无交集、可复现、短额可量化。"""

from __future__ import annotations

import json

import pytest

from core.build import generalize
from core.data import conversation_key, read_jsonl
from core.spec import TaskSpec

from .fixtures import CATALOG, TOOLS, make_task


@pytest.fixture()
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("MINIMIND_STUDIO_HOME", str(tmp_path / "home"))
    from core import paths

    paths.ensure_layout()
    return tmp_path / "home"


def _write_dataset(task: TaskSpec, rows: list[dict]) -> None:
    from core.data import to_disk_row, write_jsonl

    write_jsonl(task.dir() / "dataset.jsonl", (to_disk_row(r["conversations"]) for r in rows))


def test_generalization_disjoint_from_dataset_and_holdout(home):
    from .fixtures import make_row

    task = make_task(home)
    rows = [
        make_row("读取 src/main.ts", "file_read", {"path": "src/main.ts"}),
        make_row("列出 src 目录", "file_list", {"path": "src"}),
        make_row("跑一下 git status", "run_shell", {"command": "git status"}),
        make_row("今天天气怎么样", "unknown", {}),
    ]
    _write_dataset(task, rows[:2])
    from core.build.split import write_holdout

    write_holdout(task, rows[2:])

    result = generalize.generate_generalization(task, per_intent=3, seed=5)
    assert result["rows"] > 0
    assert result["source"] == "template"

    known = {conversation_key(r["conversations"]) for r in read_jsonl(task.dir() / "dataset.jsonl")}
    known |= {conversation_key(r["conversations"]) for r in read_jsonl(task.dir() / "holdout.jsonl")}
    produced = {conversation_key(r["conversations"]) for r in read_jsonl(task.dir() / "generalization.jsonl")}
    assert produced and not (known & produced)


def test_generalization_is_idempotent(home):
    task = make_task(home)
    first = generalize.generate_generalization(task, per_intent=2, seed=11)
    first_rows = read_jsonl(task.dir() / "generalization.jsonl")
    second = generalize.generate_generalization(task, per_intent=2, seed=11)
    second_rows = read_jsonl(task.dir() / "generalization.jsonl")
    assert first["rows"] == second["rows"]
    assert first_rows == second_rows


def test_generalization_keeps_example_arguments(home):
    task = make_task(home)
    generalize.generate_generalization(task, per_intent=2, seed=3)
    rows = read_jsonl(task.dir() / "generalization.jsonl")
    for row in rows:
        fn = json.loads(row["conversations"][-1]["tool_calls"])[0]["function"]
        if fn["name"] == "file_read":
            assert fn["arguments"].get("path")


def test_shortfall_is_reported(home):
    """catalog 说法太少时如实报 shortfall，而不是复制训练文本充数。"""
    task = make_task(
        home,
        files={
            "system": "sys",
            "tools": json.dumps(TOOLS, ensure_ascii=False),
            "catalog": "## file_read\ndesc: 读文件\nparams: path\nexamples:\n- 读取 a.ts => {\"path\": \"a.ts\"}\n",
        },
    )
    result = generalize.generate_generalization(task, per_intent=200, seed=1)
    assert result["shortfall"] > 0
    rows = read_jsonl(task.dir() / "generalization.jsonl")
    keys = [conversation_key(r["conversations"]) for r in rows]
    assert len(keys) == len(set(keys))


def test_remove_from_generalization(home):
    task = make_task(home)
    generalize.generate_generalization(task, per_intent=2, seed=4)
    rows = generalize.read_generalization(task)
    target = conversation_key(rows[0]["conversations"])
    removed = generalize.remove_from_generalization(task, {target})
    assert removed == 1
    remaining = {conversation_key(r["conversations"]) for r in generalize.read_generalization(task)}
    assert target not in remaining


def test_generalization_summary(home):
    task = make_task(home)
    generalize.generate_generalization(task, per_intent=1, seed=2)
    summary = generalize.generalization_summary(task)
    assert summary["rows"] > 0
    assert sum(summary["per_intent"].values()) == summary["rows"]
