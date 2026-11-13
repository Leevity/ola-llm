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
    assert contract["chat_template_override_sha256"] is None


def test_fingerprint_tracks_eval_and_lora_settings(home):
    from core.spec import EvalParams

    base = run_fingerprint(home, "sha-dataset", BASE, HP, "hf_peft")
    assert (
        run_fingerprint(home, "sha-dataset", BASE, HP, "hf_peft", eval_params=EvalParams(temperature=0.7))
        != base
    )
    for update in (
        {"lora_dropout": 0.2},
        {"lora_alpha": 64},
        {"target_modules": ["q_proj"]},
    ):
        assert run_fingerprint(home, "sha-dataset", BASE, HP.model_copy(update=update), "hf_peft") != base


def test_fingerprint_tracks_chat_template_and_tokenizer_files(home, tmp_path):
    tok = tmp_path / "tok"
    tok.mkdir()
    (tok / "tokenizer.json").write_text("{}", encoding="utf-8")
    ref = BASE.model_copy(update={"tokenizer_path": str(tok)})
    first = run_fingerprint(home, "sha-dataset", ref, HP, "minimind")

    (tok / "chat_template.jinja").write_text("hello", encoding="utf-8")
    with_template = run_fingerprint(home, "sha-dataset", ref, HP, "minimind")
    assert with_template != first

    (tok / "tokenizer.json").write_text('{"version": 2}', encoding="utf-8")
    assert run_fingerprint(home, "sha-dataset", ref, HP, "minimind") != with_template


def test_build_fingerprint_tracks_generation_settings(home):
    a = build_fingerprint(home, "template")
    b = build_fingerprint(home, "template")
    assert a == b
    changed = home.model_copy(deep=True)
    changed.generation.variants_per_intent += 1
    assert build_fingerprint(changed, "template") != a
