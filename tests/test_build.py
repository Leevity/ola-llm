import json

import pytest

from core.build import import_jsonl
from core.build.template import catalog_from_jsonl, expand, parse_catalog
from core.build.writer import merge_rows
from core.data import normalize_conversations, read_jsonl, target_call, user_text
from core.spec import TaskSpec
from core.tokens import TokenizerAdapter

from .fixtures import CATALOG, TOOLS, make_row, make_task
from .fixtures.fake_tokenizer import FakeTokenizer, make_adapter


@pytest.fixture()
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("MINIMIND_STUDIO_HOME", str(tmp_path / "home"))
    from core import paths

    paths.ensure_layout()
    return tmp_path / "home"


def test_catalog_parsing():
    intents = parse_catalog(CATALOG)
    assert [i.name for i in intents] == ["file_read", "file_list", "run_shell", "unknown"]
    assert intents[0].params == ["path"]
    assert intents[0].examples[1].arguments == {"path": "README.md"}
    assert intents[1].examples[1].arguments == {}


def test_expand_produces_no_conflicts_and_keeps_params():
    rows = expand(
        system_prompt="sys",
        tools=TOOLS,
        catalog_text=CATALOG,
        variants_per_intent=6,
        param_samples_per_intent=4,
        unknown_min=3,
        seed=7,
    )
    labels = {}
    for row in rows:
        text = user_text(row["conversations"])
        call = target_call(row["conversations"])
        assert call is not None
        key = " ".join(text.split())
        assert key not in labels, f"同句重复：{text}"
        labels[key] = call["name"]

    by_intent = {}
    with_args = 0
    for row in rows:
        call = target_call(row["conversations"])
        by_intent[call["name"]] = by_intent.get(call["name"], 0) + 1
        if call["arguments"]:
            with_args += 1
    assert set(by_intent) == {"file_read", "file_list", "run_shell", "unknown"}
    assert by_intent["unknown"] == 3
    assert with_args >= 6


def test_expand_rejects_intent_missing_from_tools():
    catalog = CATALOG + "\n## ghost_tool\nexamples:\n- 做点什么 => {}\n"
    with pytest.raises(ValueError):
        expand(system_prompt="sys", tools=TOOLS, catalog_text=catalog)


def test_template_roundtrip_is_idempotent(home, tmp_path):
    task = make_task(home)
    adapter = FakeTokenizer()
    dataset = tmp_path / "legacy.jsonl"
    rows = [
        make_row("读取 a.ts", "file_read", {"path": "a.ts"}),
        make_row("列出 src", "file_list", {"path": "src"}),
        make_row("执行 ls", "run_shell", {"command": "ls"}),
        make_row("今天天气如何", "unknown", {}),
    ]
    dataset.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")

    first = import_jsonl(task, dataset, make_adapter())
    second = import_jsonl(task, dataset, make_adapter())
    assert first["sha256"] == second["sha256"]

    # 落盘时 tools / tool_calls 必须是 JSON 字符串（上游 SFTDataset 的 Features 要求），
    # 读回来解析后应与原始行等价。
    stored = read_jsonl(task.dir() / "dataset.jsonl")[0]
    assert isinstance(stored["conversations"][0]["tools"], str)
    assert isinstance(stored["conversations"][-1]["tool_calls"], str)
    assert normalize_conversations(stored["conversations"]) == rows[0]["conversations"]

    catalog = catalog_from_jsonl(task.dir() / "dataset.jsonl")
    assert "## file_read" in catalog
    assert '"path": "a.ts"' in catalog


def test_dataset_key_survives_normalization():
    row = make_row("读取 a.ts", "file_read", {"path": "a.ts"})
    from core.data import to_disk_row

    disk = to_disk_row(row["conversations"])
    assert isinstance(disk["conversations"][0]["tools"], str)
    assert isinstance(disk["conversations"][-1]["tool_calls"], str)

    normalized, dropped = merge_rows([disk, disk])
    assert len(normalized) == 1 and dropped == 1
    assert target_call(normalized[0]["conversations"]) == {"name": "file_read", "arguments": {"path": "a.ts"}}
