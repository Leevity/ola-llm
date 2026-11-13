"""发布包：manifest 结构、校验规则、zip 打包（用假 run 目录，不需要 GPU）。"""

from __future__ import annotations

import json
import zipfile
from pathlib import Path

import pytest

from core import paths, publish
from core.spec import (
    BaseRef,
    DatasetRef,
    EngineRef,
    HyperParams,
    RunSpec,
    TaskSpec,
    dump_yaml,
    sha256_file,
)


@pytest.fixture()
def fake_run(tmp_path, monkeypatch):
    monkeypatch.setenv("MINIMIND_STUDIO_HOME", str(tmp_path / "home"))
    paths.ensure_layout()

    task_dir = paths.task_dir("demo")
    task_dir.mkdir(parents=True)
    (task_dir / "system.txt").write_text("你是路由器。\n", encoding="utf-8")
    (task_dir / "tools.json").write_text(
        json.dumps(
            [{"type": "function", "function": {"name": "file_read", "parameters": {"type": "object"}}}],
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    task = TaskSpec(id="demo", name="示例", base="minimind-3")
    task.save()

    run = runs_fixture("demo", tmp_path)
    run.save()
    (run.dir() / "dataset.jsonl").write_text('{"conversations": []}\n', encoding="utf-8")
    (run.dir() / "lora.pth").write_bytes(b"fake-lora-weights")
    (run.dir() / "console.log").write_text("secret log\n", encoding="utf-8")
    (run.dir() / "exports" / "lora").mkdir(parents=True)
    (run.dir() / "exports" / "lora" / "lora.pth").write_bytes(b"fake-lora-weights")
    return run, task


def runs_fixture(task_id: str, tmp_path: Path) -> RunSpec:
    base = tmp_path / "base.pth"
    base.write_bytes(b"base-weights")
    return RunSpec(
        run_id="20260101-0000-abcd",
        task_id=task_id,
        status="done",
        fingerprint="f" * 64,
        base=BaseRef(
            name="minimind-3",
            path=str(base),
            sha256=sha256_file(base),
            format="minimind_pth",
            hidden_size=768,
            num_hidden_layers=8,
        ),
        engine=EngineRef(name="minimind"),
        dataset=DatasetRef(file="dataset.jsonl", sha256="d" * 64, rows=10, tokens_max=900),
        hyperparams=HyperParams(epochs=3, batch_size=2, max_seq_len=1000),
    )


def test_manifest_shape(fake_run):
    run, task = fake_run
    manifest = publish.build_manifest(run, task)

    assert manifest["schema"] == "minimind-studio.model/1"
    assert manifest["task"]["id"] == "demo"
    assert manifest["base"]["sha256"]
    assert manifest["training"]["rows"] == 10
    assert manifest["tools_sha256"] == task.tools_sha256()
    assert [f["path"] for f in manifest["files"]] == ["exports/lora/lora.pth"]
    assert manifest["files"][0]["sha256"] == sha256_file(run.dir() / "exports" / "lora" / "lora.pth")


def test_verify_rejects_sensitive_and_tampered(fake_run):
    run, task = fake_run
    manifest = publish.build_manifest(run, task)
    assert publish.verify_manifest(manifest, run.dir()) == []

    (run.dir() / "exports" / "lora" / "lora.pth").write_bytes(b"tampered")
    problems = publish.verify_manifest(manifest, run.dir())
    assert any("sha256" in p for p in problems)

    manifest["files"] = [{"path": "console.log", "bytes": 11, "sha256": "x"}]
    problems = publish.verify_manifest(manifest, run.dir())
    assert any("禁止发布" in p for p in problems)


def test_verify_flags_absolute_paths(fake_run):
    run, task = fake_run
    readme = run.dir() / "exports" / "README.txt"
    readme.write_text("模型在 D:\\llm\\minimind\\out 下\n", encoding="utf-8")
    manifest = publish.build_manifest(run, task)
    problems = publish.verify_manifest(manifest, run.dir())
    assert any("绝对路径" in p for p in problems)


def test_verify_requires_tools_sha(fake_run):
    run, task = fake_run
    manifest = publish.build_manifest(run, task)
    manifest["tools_sha256"] = ""
    assert any("tools_sha256" in p for p in publish.verify_manifest(manifest, run.dir()))


def test_archive_contains_manifest_and_files(fake_run):
    run, task = fake_run
    result = publish.build_archive(run, task, version="9.9.9")

    target = Path(result["path"])
    assert target.exists() and target.parent == paths.dist_dir()
    assert result["version"] == "9.9.9"
    with zipfile.ZipFile(target) as zf:
        names = set(zf.namelist())
        assert {"manifest.json", "README.md", "exports/lora/lora.pth"} <= names
        stored = json.loads(zf.read("manifest.json"))
    assert stored["version"] == "9.9.9"
    assert stored["schema"] == "minimind-studio.model/1"
    assert result["sha256"] == sha256_file(target)


def test_manifest_falls_back_to_raw_lora(fake_run):
    run, task = fake_run
    import shutil

    shutil.rmtree(run.dir() / "exports")
    manifest = publish.build_manifest(run, task)
    assert [f["path"] for f in manifest["files"]] == ["lora.pth"]


def test_dump_yaml_roundtrip(fake_run):
    run, _task = fake_run
    path = run.dir() / "extra.yaml"
    dump_yaml({"a": 1, "b": ["x"]}, path)
    assert "a: 1" in path.read_text(encoding="utf-8")
