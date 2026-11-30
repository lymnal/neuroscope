"""
The artifact script, end to end, without the gated model.

backend/scripts/run_bench_local.py writes the file the leaderboard ships as
its headline result, and until now nothing executed it short of a ~50-minute
Llama run. Here it runs against the tiny in-memory model, on the same reduced-
precision CPU path (bfloat16) the real run uses, so the provenance fields, the
publish guard and the control row are all checked on every CI run.

The publish guard matters most. This script overwrites the one file the
deployed page presents as its result, so the tests below pin what may replace
it: a run in which all six techniques completed, and nothing less by default.
"""

from __future__ import annotations

import copy
import importlib.util
import json
import shutil
import subprocess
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


SIX = "arditi,wollschlager,cosmic,cheng,maskey,herring"


def _fake_techniques(monkeypatch, failing: frozenset = frozenset(), *, how: str = "raises") -> None:
    """
    Stand in for the techniques, and make the named ones fail in one of the two
    ways a technique fails for real: run_bench raises, or it returns a row that
    carries an error.

    One real Arditi run is made and every technique is answered with a copy of
    it. These tests are about the script's bookkeeping, not the techniques
    (test_full_run_publishes_a_self_describing_artifact runs those for real).
    """
    from refusal_bench import runner

    real = runner.run_bench
    cached = []

    def fake(*, technique_names, **kwargs):
        (name,) = technique_names
        if name in failing and how == "raises":
            raise RuntimeError("simulated crash")
        if not cached:
            cached.append(real(technique_names=["arditi"], **kwargs))
        result = copy.deepcopy(cached[0])
        if name in failing:
            result.results[0].error = "RuntimeError: simulated failure"
        return result

    monkeypatch.setattr(runner, "run_bench", fake)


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
    _fake_techniques(monkeypatch)
    assert _run(script, monkeypatch, "--no-publish", "--techniques", SIX) == 0
    assert not _artifact(tmp_path).exists()


# -----------------------------------------------------------------------------
# A run that failed must not become the shipped result
# -----------------------------------------------------------------------------

def _sentinel(tmp_path: Path) -> Path:
    path = _artifact(tmp_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('{"sentinel": true}')
    return path


@pytest.mark.parametrize("how", ["raises", "error_row"])
def test_a_failed_technique_keeps_a_six_technique_run_from_publishing(
    script, monkeypatch, tmp_path, capsys, how
):
    path = _sentinel(tmp_path)
    _fake_techniques(monkeypatch, frozenset({"cheng"}), how=how)

    # All six were asked for. Five completed.
    assert _run(script, monkeypatch, "--techniques", SIX) == 1

    assert json.loads(path.read_text()) == {"sentinel": True}
    out = capsys.readouterr().out
    assert "no completed result for ['cheng']" in out
    assert "FAILED: ['cheng']" in out


@pytest.mark.parametrize("flag", [(), ("--publish",)])
def test_a_run_where_nothing_completed_never_publishes(
    script, monkeypatch, tmp_path, capsys, flag
):
    path = _sentinel(tmp_path)
    _fake_techniques(monkeypatch, frozenset(SIX.split(",")) | {"random"})

    # --publish overrides "this run is partial", not "this run has no result":
    # an artifact with no probe numbers is one the leaderboard cannot draw.
    assert _run(script, monkeypatch, *flag) == 1

    assert json.loads(path.read_text()) == {"sentinel": True}
    # The summary still prints; it used to crash formatting a missing AUC.
    out = capsys.readouterr().out
    assert "no technique completed" in out
    assert "probe train AUC n/a" in out


def test_publish_can_still_ship_a_run_with_one_failure(script, monkeypatch, tmp_path):
    _fake_techniques(monkeypatch, frozenset({"cheng"}), how="error_row")

    assert _run(script, monkeypatch, "--techniques", SIX, "--publish") == 1

    artifact = json.loads(_artifact(tmp_path).read_text())
    assert artifact["probe_train_auc"] is not None
    assert [bool(row["error"]) for row in artifact["results"]] == [
        False, False, False, True, False, False,
    ]


# -----------------------------------------------------------------------------
# The device override is the script's, not the process's
# -----------------------------------------------------------------------------


def test_device_override_is_undone_even_when_the_run_dies(script, monkeypatch):
    import model as model_module

    original = model_module.get_device

    def refuse(name: str):
        # While the run is live the override is in force...
        assert model_module.get_device() == "cpu"
        assert model_module.get_device is not original
        raise RuntimeError("no such model")

    monkeypatch.setattr(model_module, "load_model", refuse)

    with pytest.raises(RuntimeError, match="no such model"):
        _run(script, monkeypatch)

    # ...and afterwards it is gone, so nothing else in this process inherits it.
    assert model_module.get_device is original


# -----------------------------------------------------------------------------
# git_revision
# -----------------------------------------------------------------------------


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(
        [
            "git",
            "-c", "user.name=test",
            "-c", "user.email=test@example.invalid",
            "-c", "commit.gpgsign=false",
            *args,
        ],
        cwd=repo, check=True, capture_output=True, text=True,
    ).stdout.strip()


@pytest.fixture()
def repo(script, tmp_path) -> Path:
    """
    tmp_path as a real git repository shaped like this one: harness code under
    backend/, and the script's two output files already tracked.
    """
    if shutil.which("git") is None:
        pytest.skip("git is not installed")
    (tmp_path / "backend" / "harness.py").write_text("VERSION = 1\n")
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "bench_result_local_6tech.json").write_text("{}\n")
    _artifact(tmp_path).parent.mkdir(parents=True)
    _artifact(tmp_path).write_text("{}\n")
    _git(tmp_path, "init", "-q")
    _git(tmp_path, "add", "-A")
    _git(tmp_path, "commit", "-q", "-m", "initial")
    return tmp_path


def test_revision_is_none_outside_a_git_repository(script):
    assert script._git_revision() is None


def test_a_run_from_a_clean_tree_is_not_stamped_dirty(script, monkeypatch, repo):
    head = _git(repo, "rev-parse", "--short", "HEAD")

    assert _run(script, monkeypatch, "--techniques", "arditi", "--publish") == 0

    # The run rewrote two tracked files. Stamping after that, tree-wide, is how
    # every artifact came out "-dirty" whether or not the code had changed.
    assert _git(repo, "status", "--porcelain", "--untracked-files=no") != ""
    assert json.loads(_artifact(repo).read_text())["git_revision"] == head
    # A second run, before anyone commits the first one's output, is clean too.
    assert script._git_revision() == head


def test_uncommitted_harness_changes_are_stamped_dirty(script, repo):
    head = _git(repo, "rev-parse", "--short", "HEAD")
    (repo / "backend" / "harness.py").write_text("VERSION = 2\n")
    assert script._git_revision() == f"{head}-dirty"
