"""run 是否「还活着」的判定，以及 lora_alpha 的引擎等效值。

两个 bug 都来自同一类错误——把「配置里写了什么」当成「实际发生了什么」：
* 进程被关窗口 / kill 后 run.yaml 永远停在 training，新 run 全部撞 RunConflict；
* manifest 里记着 ``lora_alpha: 0``，看起来像零缩放空训练，实际引擎根本不读它。
"""

from __future__ import annotations

import os
import time

import pytest

from core import paths, runs as runs_pkg
from core.spec import (
    BaseRef,
    EngineRef,
    HyperParams,
    RunSpec,
    dump_yaml,
    effective_lora_alpha,
)


@pytest.fixture()
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("MINIMIND_STUDIO_HOME", str(tmp_path / "home"))
    paths.ensure_layout()
    return tmp_path / "home"


def _spec(run_id: str = "20260101-0000-qqqq", status: str = "training") -> RunSpec:
    spec = RunSpec(
        run_id=run_id,
        task_id="demo",
        status=status,
        base=BaseRef(name="b", path="b.pth", format="minimind_pth"),
        engine=EngineRef(name="minimind"),
        hyperparams=HyperParams(),
    )
    spec.dir().mkdir(parents=True, exist_ok=True)
    spec.save()
    return spec


# --------------------------------------------------------------------------- #
# lora_alpha
# --------------------------------------------------------------------------- #
def test_effective_alpha_matches_engine_semantics():
    # minimind 上游 LoRA.forward 是 B(A(x))，不缩放 ⇒ 等价 alpha == rank
    assert effective_lora_alpha("minimind", 16, 0) == 16
    # PEFT 社区惯例
    assert effective_lora_alpha("hf_peft", 16, 0) == 32
    # 显式给了值就尊重，不做二次解释
    assert effective_lora_alpha("minimind", 16, 64) == 64
    assert effective_lora_alpha("hf_peft", 8, 4) == 4


def test_alpha_zero_and_rank_are_the_same_fingerprint_input():
    """0 与 rank 在 minimind 下完全等价，归一后指纹也必须一样。"""
    rank = 16
    a = HyperParams(lora_rank=rank, lora_alpha=0).model_copy(
        update={"lora_alpha": effective_lora_alpha("minimind", rank, 0)}
    )
    b = HyperParams(lora_rank=rank, lora_alpha=rank)
    assert a == b


# --------------------------------------------------------------------------- #
# 心跳 / 判死
# --------------------------------------------------------------------------- #
def test_heartbeat_fresh_is_not_stale(home):
    spec = _spec()
    runs_pkg.touch_heartbeat(spec.run_id)
    assert runs_pkg.heartbeat_age(spec.run_id) is not None
    assert runs_pkg.is_stale(spec) is False


def test_heartbeat_expired_is_stale(home):
    spec = _spec()
    runs_pkg.touch_heartbeat(spec.run_id)
    old = time.time() - (runs_pkg.HEARTBEAT_STALE_S + 60)
    os.utime(runs_pkg.heartbeat_path(spec.run_id), (old, old))
    assert runs_pkg.is_stale(spec) is True


def test_missing_heartbeat_falls_back_to_updated_at(home):
    """旧版本建的 run 没有心跳文件，只能看 updated_at。"""
    fresh = _spec("20260101-0000-fresh")
    assert runs_pkg.heartbeat_age(fresh.run_id) is None
    assert runs_pkg.is_stale(fresh) is False  # updated_at 刚刚写过

    old = _spec("20260101-0000-old")
    # RunSpec.save() 会把 updated_at 刷成现在，只能直接改盘上的 yaml 来伪造旧 run
    payload = old.model_dump(mode="json")
    payload["updated_at"] = "2020-01-01T00:00:00"
    dump_yaml(payload, old.dir() / "run.yaml")
    assert runs_pkg.is_stale(runs_pkg.load(old.run_id)) is True


def test_only_stale_does_not_kill_a_live_run(home):
    live = _spec("20260101-0000-live")
    runs_pkg.touch_heartbeat(live.run_id)
    dead = _spec("20260101-0000-dead")
    old = time.time() - (runs_pkg.HEARTBEAT_STALE_S + 60)
    runs_pkg.touch_heartbeat(dead.run_id)
    os.utime(runs_pkg.heartbeat_path(dead.run_id), (old, old))

    cleaned = runs_pkg.mark_interrupted("测试收尾", only_stale=True)

    assert cleaned == [dead.run_id]
    assert runs_pkg.load(dead.run_id).status == "failed"
    assert runs_pkg.load(dead.run_id).error["code"] == "INTERRUPTED"
    assert runs_pkg.load(live.run_id).status == "training"


def test_force_mode_cleans_everything_active(home):
    a = _spec("20260101-0000-aaaa")
    runs_pkg.touch_heartbeat(a.run_id)
    done = _spec("20260101-0000-done", status="done")

    cleaned = runs_pkg.mark_interrupted("服务重启")

    assert cleaned == [a.run_id]
    # 终态的 run 不该被碰
    assert runs_pkg.load(done.run_id).status == "done"
    assert runs_pkg.active_run() is None
