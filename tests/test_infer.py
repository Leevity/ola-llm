"""Playground 推理：命令拼接与结果归类（不真的加载模型）。"""

from __future__ import annotations

import pytest

from core import paths
from core.config import StudioConfig
from core.services import InferError, ProcessResult, infer, infer_cmd
from core.spec import BaseRef, EngineRef, HyperParams, RunSpec


@pytest.fixture()
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("MINIMIND_STUDIO_HOME", str(tmp_path / "home"))
    paths.ensure_layout()
    return tmp_path / "home"


def _run(tmp_path, engine="minimind") -> RunSpec:
    spec = RunSpec(
        run_id=f"20260101-0000-{engine[:4]}",
        task_id="demo-router",
        status="done",
        base=BaseRef(name="m", path="m.pth", format="minimind_pth"),
        engine=EngineRef(name=engine),
        hyperparams=HyperParams(epochs=3),
    )
    spec.dir().mkdir(parents=True, exist_ok=True)
    spec.save()
    return spec


class FakeRunner:
    """替代 ProcessRunner：只记录参数并回放固定事件。"""

    def __init__(self, events, code=0, cancelled=False):
        self.events = events
        self.code = code
        self.cancelled = cancelled
        self.calls: list[dict] = []

    def run(self, argv, *, cwd=None, env=None, on_event=None, on_log=None, timeout=None):
        self.calls.append({"argv": argv, "cwd": cwd, "env": env, "timeout": timeout})
        return ProcessResult(
            code=self.code,
            events=list(self.events),
            stderr_tail=["boom"] if not self.events else [],
            cancelled=self.cancelled,
        )


def test_infer_cmd_builds_runner_argv(tmp_path, home):
    spec = _run(tmp_path)
    config = StudioConfig(python="python.exe")
    argv = infer_cmd(
        spec,
        config,
        "帮我看下 README.md",
        max_new_tokens=32,
        temperature=0.7,
        top_p=0.8,
        top_k=10,
    )
    assert argv[:3] == ["python.exe", "-m", "core.engines.infer_runner"]
    assert argv[argv.index("--run-dir") + 1] == str(spec.dir())
    assert argv[argv.index("--prompt") + 1] == "帮我看下 README.md"
    assert argv[argv.index("--max-new-tokens") + 1] == "32"
    assert argv[argv.index("--temperature") + 1] == "0.7"
    assert argv[argv.index("--top-p") + 1] == "0.8"
    assert argv[argv.index("--top-k") + 1] == "10"


def test_infer_returns_parsed_result(tmp_path, home):
    spec = _run(tmp_path)
    runner = FakeRunner(
        [
            {"t": "log"},
            {
                "t": "result",
                "text": '<tool_call>{"name": "file_read", "arguments": {"path": "a.ts"}}</tool_call>',
                "pred": {"name": "file_read", "arguments": {"path": "a.ts"}},
                "parsed": True,
                "elapsed_s": 6.2,
                "peak_vram_mb": 1024,
            },
        ]
    )
    result = infer(spec, object(), "读 a.ts", config=StudioConfig(), runner=runner)

    assert result["ok"] is True
    assert result["runId"] == spec.run_id
    assert result["pred"]["name"] == "file_read"
    assert result["parsed"] is True
    assert result["peak_vram_mb"] == 1024
    assert runner.calls[0]["timeout"] == 300.0
    assert runner.calls[0]["env"]["MINIMIND_STUDIO_REPO"]


def test_infer_rejects_empty_prompt(tmp_path, home):
    spec = _run(tmp_path)
    with pytest.raises(InferError) as exc:
        infer(spec, object(), "   ", config=StudioConfig(), runner=FakeRunner([]))
    assert exc.value.code == "EMPTY_PROMPT"


def test_infer_maps_child_error_event(tmp_path, home):
    spec = _run(tmp_path)
    runner = FakeRunner([{"t": "error", "code": "NO_LORA", "message": "缺少 lora.pth"}], code=2)
    with pytest.raises(InferError) as exc:
        infer(spec, object(), "读 a.ts", config=StudioConfig(), runner=runner)
    assert exc.value.code == "NO_LORA"
    assert "lora.pth" in exc.value.message


def test_infer_no_event_is_no_result(tmp_path, home):
    spec = _run(tmp_path)
    runner = FakeRunner([], code=3)
    with pytest.raises(InferError) as exc:
        infer(spec, object(), "读 a.ts", config=StudioConfig(), runner=runner)
    assert exc.value.code == "NO_RESULT"
    assert "boom" in exc.value.message


def test_infer_cancelled(tmp_path, home):
    spec = _run(tmp_path)
    runner = FakeRunner([], code=1, cancelled=True)
    with pytest.raises(InferError) as exc:
        infer(spec, object(), "读 a.ts", config=StudioConfig(), runner=runner)
    assert exc.value.code == "CANCELLED"


def test_hf_peft_engine_still_uses_same_entrypoint(tmp_path, home):
    spec = _run(tmp_path, engine="hf_peft")
    argv = infer_cmd(spec, StudioConfig(), "hi")
    assert argv[argv.index("--run-dir") + 1] == str(spec.dir())
