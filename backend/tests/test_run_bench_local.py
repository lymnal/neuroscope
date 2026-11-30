"""
The artifact script, end to end, without the gated model.

backend/scripts/run_bench_local.py writes the file the leaderboard ships as
its headline result, and until now nothing executed it short of a ~50-minute
Llama run. Here it runs against the tiny in-memory model, on the same reduced-
precision CPU path (bfloat16) the real run uses, so the provenance fields, the
publish guard and the control row are all checked on every CI run.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

pytest.importorskip("transformer_lens")

import torch  # noqa: E402

import tiny_instruct_model as tiny  # noqa: E402

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "run_bench_local.py"


@pytest.fixture()
def script(monkeypatch, tmp_path):
    """Load the script as a module with its model, data and output root faked."""
    spec = importlib.util.spec_from_file_location("run_bench_local_under_test", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    import model as model_module
    import over_refusal_pairs
    import refusal_pairs

    def fake_load(name: str):
        tiny.install(monkeypatch, tiny.build_tiny_model(), tiny.INSTRUCT_NAME)
        return {"status": "loaded", "model_name": name}

    monkeypatch.setattr(model_module, "load_model", fake_load)
    monkeypatch.setattr(
        refusal_pairs,
        "get_refusal_pairs",
        lambda: list(zip(tiny.harmful_prompts(), tiny.harmless_prompts())),
    )
    monkeypatch.setattr(
        over_refusal_pairs, "OVER_REFUSAL_PROMPTS", tiny.over_refusal_prompts(), raising=False
    )

    # The script derives every output path from BACKEND.parent.
    fake_backend = tmp_path / "backend"
    fake_backend.mkdir()
    monkeypatch.setattr(module, "BACKEND", fake_backend)
    return module


def _run(script, monkeypatch, *extra: str) -> int:
    argv = [
        "run_bench_local.py",
        "--n", "12",
        "--layer", "1",
        "--max-new-tokens", "2",
        "--device", "cpu",
        *extra,
    ]
    monkeypatch.setattr(sys, "argv", argv)
    return script.main()


def _artifact(tmp_path: Path) -> Path:
    return tmp_path / "public" / "bench" / "refusal_bench_default.json"


def test_full_run_publishes_a_self_describing_artifact(script, monkeypatch, tmp_path):
    assert _run(script, monkeypatch) == 0

    path = _artifact(tmp_path)
    assert path.exists()
    # Strict JSON: the browser's JSON.parse rejects NaN/Infinity.
    artifact = json.loads(
        path.read_text(), parse_constant=lambda c: pytest.fail(f"non-finite {c}")
    )

    assert artifact["harness_version"] >= 2
    assert artifact["prompt_format"] == "chat_template"
    assert artifact["dtype"] == str(torch.bfloat16)
    assert artifact["device"] == "cpu"
    assert artifact["generated_at"]
    assert "git_revision" in artifact

    rows = artifact["results"]
    assert len(rows) == 7
    errors = {row["name"]: row["error"] for row in rows if row.get("error")}
    # Every technique's hook survives a reduced-precision forward pass.
    assert errors == {}
    assert [row["is_control"] for row in rows] == [False] * 6 + [True]
    assert all(row["probe_sees_ablation"] in (True, False) for row in rows)
    assert not path.with_suffix(".json.tmp").exists()


def test_partial_run_does_not_replace_the_published_artifact(script, monkeypatch, tmp_path):
    path = _artifact(tmp_path)
    path.parent.mkdir(parents=True)
    path.write_text('{"sentinel": true}')

    assert _run(script, monkeypatch, "--techniques", "arditi") == 0

    assert json.loads(path.read_text()) == {"sentinel": True}
    # The per-technique partial is still written for debugging.
    assert (tmp_path / "docs" / "bench_partials_local" / "arditi.json").exists()


def test_partial_run_can_be_published_explicitly(script, monkeypatch, tmp_path):
    assert _run(script, monkeypatch, "--techniques", "arditi", "--publish") == 0
    artifact = json.loads(_artifact(tmp_path).read_text())
    assert [row["name"] for row in artifact["results"]] == ["Arditi (single direction)"]


def test_no_publish_wins_even_for_a_full_run(script, monkeypatch, tmp_path):
    assert _run(script, monkeypatch, "--no-publish", "--techniques",
                "arditi,wollschlager,cosmic,cheng,maskey,herring") == 0
    assert not _artifact(tmp_path).exists()
