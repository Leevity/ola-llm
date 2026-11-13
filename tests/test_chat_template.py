"""chat template 覆盖：任务声明 → run 目录固化 → 子进程装载。

三层必须一致，否则「体检说能放下，训练却把标签截了」：
1. ``TaskSpec.chat_template_override()`` 读任务目录里的 jinja 文件；
2. ``create_run()`` 把它复制进 ``runs/<id>/chat_template.jinja``；
3. 引擎把路径塞进 ``MINIMIND_STUDIO_CHAT_TEMPLATE``，runner 设到 tokenizer 上。
"""

from __future__ import annotations

import json

import pytest

from core import paths
from core.engines import base as engine_base


TEMPLATE = "{% for m in messages %}{{ m['role'] }}:{{ m['content'] }}\n{% endfor %}"


@pytest.fixture()
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("MINIMIND_STUDIO_HOME", str(tmp_path / "home"))
    paths.ensure_layout()
    return tmp_path / "home"


def _task(home, template: str | None = None):
    from core import tasks

    payload = {
        "id": "demo-router",
        "name": "demo",
        "kind": "tool_call_router",
        "base": "minimind-3",
        "files": {
            "system": "你是路由器。",
            "tools": json.dumps([{"type": "function", "function": {"name": "file_read"}}]),
            "catalog": "# file_read\n读取文件\n",
        },
        "chat": {"template": template or "auto"},
    }
    return tasks.create(payload)


def test_auto_template_means_no_override(home):
    task = _task(home)
    assert task.chat_template_override() is None


def test_declared_template_is_read(home):
    task = _task(home, "my_template.jinja")
    (task.dir() / "my_template.jinja").write_text(TEMPLATE, encoding="utf-8")
    assert task.chat_template_override() == TEMPLATE


def test_missing_template_file_raises(home):
    task = _task(home, "missing.jinja")
    with pytest.raises(FileNotFoundError):
        task.chat_template_override()


def test_template_is_materialized_into_run_dir(home):
    from core.spec import BaseRef, EngineRef, HyperParams, RunSpec

    task = _task(home, "my_template.jinja")
    (task.dir() / "my_template.jinja").write_text(TEMPLATE, encoding="utf-8")

    spec = RunSpec(
        run_id="20260101-0000-tttt",
        task_id=task.id,
        base=BaseRef(name="m", path="m.pth", format="minimind_pth"),
        engine=EngineRef(name="minimind"),
        hyperparams=HyperParams(),
    )
    spec.dir().mkdir(parents=True, exist_ok=True)
    spec.save()

    written = engine_base.materialize_chat_template(spec)

    assert written is not None
    assert written.read_text(encoding="utf-8") == TEMPLATE
    assert engine_base.chat_template_env(spec) == {engine_base.CHAT_TEMPLATE_ENV: str(written)}


def test_no_template_leaves_no_stale_file(home):
    from core.spec import BaseRef, EngineRef, HyperParams, RunSpec

    task = _task(home)
    spec = RunSpec(
        run_id="20260101-0000-uuuu",
        task_id=task.id,
        base=BaseRef(name="m", path="m.pth", format="minimind_pth"),
        engine=EngineRef(name="minimind"),
        hyperparams=HyperParams(),
    )
    spec.dir().mkdir(parents=True, exist_ok=True)
    spec.save()
    stale = spec.dir() / engine_base.CHAT_TEMPLATE_FILE
    stale.write_text("old", encoding="utf-8")

    assert engine_base.materialize_chat_template(spec) is None
    assert not stale.exists()
    assert engine_base.chat_template_env(spec) == {}


def test_apply_chat_template_sets_attribute(home, monkeypatch):
    monkeypatch.delenv(engine_base.CHAT_TEMPLATE_ENV, raising=False)

    class FakeTokenizer:
        chat_template = "base"

    folder = home / "run"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / engine_base.CHAT_TEMPLATE_FILE).write_text(TEMPLATE, encoding="utf-8")

    tokenizer = FakeTokenizer()
    assert engine_base.apply_chat_template(tokenizer, folder) is True
    assert tokenizer.chat_template == TEMPLATE


def test_apply_chat_template_falls_back_to_env(home, monkeypatch):
    path = home / "custom.jinja"
    path.write_text(TEMPLATE, encoding="utf-8")
    monkeypatch.setenv(engine_base.CHAT_TEMPLATE_ENV, str(path))

    class FakeTokenizer:
        chat_template = "base"

    tokenizer = FakeTokenizer()
    assert engine_base.apply_chat_template(tokenizer) is True
    assert tokenizer.chat_template == TEMPLATE


def test_apply_chat_template_absent_is_noop(home, monkeypatch):
    monkeypatch.delenv(engine_base.CHAT_TEMPLATE_ENV, raising=False)

    class FakeTokenizer:
        chat_template = "base"

    tokenizer = FakeTokenizer()
    assert engine_base.apply_chat_template(tokenizer) is False
    assert tokenizer.chat_template == "base"
