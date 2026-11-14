"""GGUF / Ollama 导出链路的离线验收：真子进程 + 假 converter，不需要 GPU / llama.cpp。

CI 里不可能 clone 并编译 llama.cpp，但导出子进程的参数传递、status.json 状态机、
Ollama Modelfile 生成都必须被覆盖 —— 这里用一个只写 GGUF magic 的假脚本替代
converter，其余全部走生产代码。
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from core.config import StudioConfig
from core.engines.convert import export as export_pkg

ROOT = Path(__file__).resolve().parents[1]

FAKE_CONVERTER = """\
import pathlib, sys
args = sys.argv[1:]
out = pathlib.Path(args[args.index("--outfile") + 1])
out.parent.mkdir(parents=True, exist_ok=True)
out.write_bytes(b"GGUF" + b"\\0" * 64)
print("fake converter ok")
"""

RUN_YAML = """\
task_id: demo
eval:
  temperature: 0.0
  top_p: 0.95
  top_k: 50
  max_new_tokens: 96
  seed: 42
"""


class _StubRun:
    """export_cmd / read_status / availability 只用到 dir() 与 base.tokenizer_path。"""

    def __init__(self, path: Path):
        self._path = path
        self.base = SimpleNamespace(tokenizer_path=None)

    def dir(self) -> Path:
        return self._path


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("MINIMIND_STUDIO_HOME", str(tmp_path / "home"))
    from core import paths

    paths.ensure_layout()
    return tmp_path / "home"


@pytest.fixture
def fake_llama(tmp_path: Path) -> Path:
    folder = tmp_path / "fake_llama.cpp"
    folder.mkdir()
    (folder / "convert_hf_to_gguf.py").write_text(FAKE_CONVERTER, encoding="utf-8")
    return folder


@pytest.fixture
def fake_run(tmp_path: Path) -> Path:
    run_dir = tmp_path / "runs" / "demo"
    (run_dir / "exports" / "merged").mkdir(parents=True)
    (run_dir / "exports" / "merged" / "config.json").write_text("{}", encoding="utf-8")
    (run_dir / "run.yaml").write_text(RUN_YAML, encoding="utf-8")
    return run_dir


def test_llama_cpp_root_detects_env_and_common_paths(home, fake_llama, monkeypatch):
    monkeypatch.setenv("MINIMIND_STUDIO_LLAMA_CPP", str(fake_llama))
    config = StudioConfig()
    assert config.llama_cpp_root() == fake_llama
    assert config.llama_cpp_convert_script() == fake_llama / "convert_hf_to_gguf.py"
    assert config.llama_quantize_bin() is None


def test_export_cmd_injects_converter_env(home, fake_llama, tmp_path):
    config = StudioConfig(llama_cpp_dir=str(fake_llama))
    cmd = export_pkg.export_cmd(_StubRun(tmp_path / "runs" / "demo"), config, ["gguf", "ollama"])
    assert cmd["env"]["MINIMIND_STUDIO_LLAMA_CPP"] == str(fake_llama)
    assert "gguf-py" in cmd["env"]["MINIMIND_STUDIO_LLAMA_CPP_PYTHONPATH"]


def test_gguf_and_ollama_export_subprocess(home, fake_llama, fake_run):
    env = dict(os.environ)
    env["MINIMIND_STUDIO_LLAMA_CPP"] = str(fake_llama)
    env["PYTHONIOENCODING"] = "utf-8"
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "core.engines.convert.export_runner",
            "--run-dir",
            str(fake_run),
            "--formats",
            "gguf,ollama",
        ],
        cwd=str(ROOT),
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    assert proc.returncode == 0, (proc.stdout, proc.stderr)

    gguf = fake_run / "exports" / "gguf" / "model-f16.gguf"
    modelfile = fake_run / "exports" / "ollama" / "Modelfile"
    assert gguf.exists() and gguf.read_bytes().startswith(b"GGUF")
    assert modelfile.exists() and "FROM ./../gguf/" in modelfile.read_text(encoding="utf-8")

    status = json.loads((fake_run / "exports" / "status.json").read_text(encoding="utf-8"))
    assert status["formats"]["gguf"]["state"] == "done"
    assert status["formats"]["ollama"]["state"] == "done"
    assert export_pkg.read_status(_StubRun(fake_run))["formats"]["gguf"]["state"] == "done"


def test_availability_without_llama_cpp_is_actionable(home, fake_run, monkeypatch):
    monkeypatch.delenv("MINIMIND_STUDIO_LLAMA_CPP", raising=False)
    config = StudioConfig()
    items = {i["format"]: i for i in export_pkg.availability(_StubRun(fake_run), config)}
    assert items["gguf"]["available"] is False
    assert "setup_llama_cpp.py" in items["gguf"]["reason"]
