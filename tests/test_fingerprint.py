import pytest

from core.fingerprints import build_fingerprint, run_fingerprint, task_contract
from core.spec import BaseRef, HyperParams

from .fixtures import CATALOG, TOOLS, make_row, make_task


@pytest.fixture()
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("MINIMIND_STUDIO_HOME", str(tmp_path / "home"))
    from core import paths
    from core import tasks as tasks_pkg
    import json

    paths.ensure_layout()
    payload = {
        "id": "demo-router",
        "base": "minimind-3",
        "files": {"system": "sys", "tools": json.dumps(TOOLS), "catalog": CATALOG},
    }
    return tasks_pkg.create(payload)


BASE = BaseRef(name="m", path="m.pth", sha256="abc", format="minimind_pth", hidden_size=768, num_hidden_layers=8)
HP = HyperParams(epochs=3, batch_size=4, max_seq_len=1024)


def test_fingerprint_is_stable_and_ignores_irrelevant_fields(home):
    from core import tasks as tasks_pkg

    first = run_fingerprint(home, "sha-dataset", BASE, HP, "minimind")
    second = run_fingerprint(home, "sha-dataset", BASE, HP.model_copy(), "minimind")
    assert first == second
    assert len(first) == 64

    # 只改展示名，不影响指纹
    tasks_pkg.update(home.id, {**home.model_dump(mode="json"), "name": "改个名字"})
    renamed = tasks_pkg.get(home.id)
    assert run_fingerprint(renamed, "sha-dataset", BASE, HP, "minimind") == first


def test_fingerprint_changes_with_every_driver(home):
    base_fp = run_fingerprint(home, "sha-dataset", BASE, HP, "minimind")
    assert run_fingerprint(home, "sha-other", BASE, HP, "minimind") != base_fp
    assert run_fingerprint(home, "sha-dataset", BASE, HP.model_copy(update={"epochs": 4}), "minimind") != base_fp
    assert run_fingerprint(home, "sha-dataset", BASE, HP, "hf_peft") != base_fp
    assert (
        run_fingerprint(
            home,
            "sha-dataset",
            BASE.model_copy(update={"sha256": "def"}),
            HP,
            "minimind",
        )
        != base_fp
    )


def test_task_contract_covers_tools_and_prompt(home):
    contract = task_contract(home)
    assert contract["tools_sha256"]
    assert contract["system_prompt_sha256"]
    assert contract["chat"]["template"] == "auto"
    assert contract["checks"]["min_intent_accuracy"] == 0.9


def test_build_fingerprint_tracks_generation_settings(home):
    a = build_fingerprint(home, "template")
    b = build_fingerprint(home, "template")
    assert a == b
    changed = home.model_copy(deep=True)
    changed.generation.variants_per_intent += 1
    assert build_fingerprint(changed, "template") != a
