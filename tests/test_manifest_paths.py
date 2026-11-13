"""manifest 的绝对路径检测：漏判会把本机路径发到公网，多判会把正常仓库名拒掉。"""

from __future__ import annotations

import pytest

from core.publish.manifest import ABS_PATH_RE


@pytest.mark.parametrize(
    "text",
    [
        "C:/Users/x",
        "D:\\llm\\minimind",
        "c:\\temp\\a.bin",
        "\\\\server\\share\\x",
        "/home/user/model",
        "/Users/alice/model",
        "/var/tmp/x",
        "see C:/tmp/a",
        "D:/models/minimind-3",
    ],
)
def test_detects_absolute_paths(text):
    assert ABS_PATH_RE.search(text)


@pytest.mark.parametrize(
    "text",
    [
        "https://huggingface.co",
        "http://127.0.0.1:8730/api",
        "a/b",
        "models/minimind-3",
        "~/.minimind-studio",
        "adapter_model.safetensors",
        "minimind-studio-oda-1.0.0.zip",
        "repo:me/model",
    ],
)
def test_ignores_relative_and_urls(text):
    assert not ABS_PATH_RE.search(text)


def test_manifest_verify_flags_windows_and_posix_paths(tmp_path):
    from core.publish.manifest import verify_manifest

    root = tmp_path / "run"
    root.mkdir()
    target = root / "note.txt"
    target.write_text("C:/Users/me/secret.txt", encoding="utf-8")
    manifest = {
        "schema": "minimind-studio.model/1",
        "files": [{"path": "note.txt", "bytes": target.stat().st_size}],
    }

    problems = verify_manifest(manifest, root)
    assert any("绝对路径" in problem or "路径" in problem for problem in problems), problems
