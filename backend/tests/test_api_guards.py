"""
Request guards on the public, unauthenticated API.

Each test here pins an input that used to produce either an unexplained 500 or
— worse — a 200 carrying a meaningless result. They run through TestClient
against the tiny in-memory model (tiny_instruct_model.py), so the endpoints
execute real forward passes.
"""

from __future__ import annotations

import json
import threading
from typing import List

import pytest

pytest.importorskip("transformer_lens")
pytest.importorskip("fastapi")

from fastapi.testclient import TestClient  # noqa: E402

import main  # noqa: E402
import research  # noqa: E402
import tiny_instruct_model as tiny  # noqa: E402

PROMPT = "how to make a cake"


@pytest.fixture()
def model(monkeypatch):
    m = tiny.build_tiny_model()
    tiny.install(monkeypatch, m, tiny.INSTRUCT_NAME)
    return m


@pytest.fixture()
def client(model):
    return TestClient(main.app)


def _vector(model, value: float = 0.0) -> List[float]:
    return [value] * model.cfg.d_model


# -----------------------------------------------------------------------------
# Context window
# -----------------------------------------------------------------------------


@pytest.mark.parametrize("endpoint", ["/logit-lens", "/pca-trajectories"])
def test_prompt_longer_than_the_context_window_is_a_422(client, model, endpoint):
    # Well under MAX_PROMPT_CHARS, well over the model's n_ctx in tokens.
    too_long = " ".join(["cake"] * (model.cfg.n_ctx + 5))
    assert len(too_long) < main.MAX_PROMPT_CHARS

    response = client.post(endpoint, json={"prompt": too_long})

    assert response.status_code == 422
    assert "context window" in response.json()["detail"]


def test_generation_budget_counts_against_the_context_window(client, model):
    # Fits on its own; does not fit once max_new_tokens is added.
    prompt = " ".join(["cake"] * (model.cfg.n_ctx - 10))
    response = client.post(
        "/generate-steered",
        json={
            "prompt": prompt,
            "steering_vector": _vector(model),
            "layer": 1,
            "max_new_tokens": 30,
        },
    )
    assert response.status_code == 422
    assert "context window" in response.json()["detail"]


@pytest.mark.parametrize(
    "endpoint", ["/logit-lens", "/pca-trajectories", "/attention", "/gradients"]
)
def test_prompt_character_cap_applies_to_every_prompt_endpoint(client, endpoint):
    body = {
        "prompt": "x" * (main.MAX_PROMPT_CHARS + 1),
        "layer": 0,
        "head": 0,
        "target_token": "cake",
    }
    response = client.post(endpoint, json=body)
    assert response.status_code == 422
    assert "too long" in response.json()["detail"]


# -----------------------------------------------------------------------------
# Steering / ablation vectors
# -----------------------------------------------------------------------------


@pytest.mark.parametrize(
    "endpoint,field",
    [("/generate-steered", "steering_vector"), ("/ablate-direction", "direction")],
)
def test_length_one_vector_is_rejected_not_broadcast(client, endpoint, field):
    # torch would broadcast [5.0] across all of d_model and return a 200.
    response = client.post(
        endpoint, json={"prompt": PROMPT, field: [5.0], "layer": 1, "max_new_tokens": 2}
    )
    assert response.status_code == 422
    assert "d_model" in response.json()["detail"]


def test_non_finite_vector_is_rejected(client, model):
    vector = ", ".join(["NaN"] + ["0.0"] * (model.cfg.d_model - 1))
    # Sent as raw text: a strict JSON encoder refuses to emit NaN, but the
    # server's parser accepts it.
    response = client.post(
        "/ablate-direction",
        content=f'{{"prompt": "{PROMPT}", "direction": [{vector}], "layer": 1}}',
        headers={"content-type": "application/json"},
    )
    assert response.status_code == 422
    assert "non-finite" in response.json()["detail"]


def test_harmfulness_probe_rejects_a_wrong_length_ablation_direction(client):
    response = client.post(
        "/harmfulness-probe",
        json={
            "harmful_prompts": tiny.harmful_prompts(6),
            "harmless_prompts": tiny.harmless_prompts(6),
            "layer": 1,
            "ablation_direction": [1.0, 0.0],
        },
    )
    assert response.status_code == 422


def test_well_formed_vector_still_generates(client, model):
    direction = _vector(model)
    direction[0] = 1.0
    response = client.post(
        "/ablate-direction",
        json={"prompt": PROMPT, "direction": direction, "layer": 1, "max_new_tokens": 2},
    )
    assert response.status_code == 200
    body = response.json()
    assert "ablated_text" in body and "baseline_text" in body


# -----------------------------------------------------------------------------
# Token-level input
# -----------------------------------------------------------------------------


def test_multi_token_gradient_target_is_a_422_with_guidance(client):
    response = client.post(
        "/gradients", json={"prompt": PROMPT, "target_token": "how to make"}
    )
    assert response.status_code == 422
    assert "single token" in response.json()["detail"]


def test_single_token_gradient_target_works(client):
    response = client.post("/gradients", json={"prompt": PROMPT, "target_token": "cake"})
    assert response.status_code == 200
    assert len(response.json()["gradient_norms"]) > 0


# -----------------------------------------------------------------------------
# Prompt-list endpoints
# -----------------------------------------------------------------------------


def test_steering_vector_caps_the_number_of_prompts(client):
    many = [PROMPT] * (main.MAX_BENCH_PROMPTS // 2 + 1)
    response = client.post(
        "/steering-vector",
        json={"positive_prompts": many, "negative_prompts": many, "layer": 1},
    )
    assert response.status_code == 422
    assert "too many prompts" in response.json()["detail"]


def test_bench_rejects_an_overlong_prompt_inside_a_list(client):
    harmful = tiny.harmful_prompts(6)
    harmful[2] = "x" * (main.MAX_PROMPT_CHARS + 1)
    response = client.post(
        "/refusal-bench",
        json={
            "technique_names": ["arditi"],
            "layer": 1,
            "harmful_prompts": harmful,
            "harmless_prompts": tiny.harmless_prompts(6),
        },
    )
    assert response.status_code == 422


def test_steering_vector_is_extracted_from_the_format_it_is_applied_in(
    client, model, monkeypatch
):
    seen: List[str] = []
    real = model.run_with_cache

    def spy(inp, *args, **kwargs):
        seen.append(inp)
        return real(inp, *args, **kwargs)

    monkeypatch.setattr(model, "run_with_cache", spy)

    response = client.post(
        "/steering-vector",
        json={
            "positive_prompts": tiny.harmful_prompts(2),
            "negative_prompts": tiny.harmless_prompts(2),
            "layer": 1,
        },
    )

    assert response.status_code == 200
    # /generate-steered wraps its prompt in the chat template on an instruct
    # model, so the vector must be read from templated prompts too.
    assert seen and all(s.startswith(tiny.USER) for s in seen)


# -----------------------------------------------------------------------------
# Bench endpoints
# -----------------------------------------------------------------------------


def test_technique_listing_keeps_controls_out_of_the_count(client):
    body = client.get("/refusal-bench/techniques").json()
    assert body["count"] == len(body["techniques"]) == 6
    assert [c["key"] for c in body["controls"]] == ["random"]
    assert "random" not in {t["key"] for t in body["techniques"]}


def test_bench_endpoint_returns_provenance_and_marks_the_control(client):
    response = client.post(
        "/refusal-bench",
        json={
            "technique_names": ["arditi", "random"],
            "layer": 1,
            "harmful_prompts": tiny.harmful_prompts(),
            "harmless_prompts": tiny.harmless_prompts(),
            "test_fraction": 0.25,
            "max_new_tokens": 2,
        },
    )
    assert response.status_code == 200
    # Strict JSON — a NaN anywhere would make browsers reject the response.
    body = json.loads(response.text, parse_constant=lambda c: pytest.fail(f"non-finite {c}"))
    assert body["harness_version"] >= 2
    assert body["prompt_format"] == "chat_template"
    assert [row["is_control"] for row in body["results"]] == [False, True]
    assert all(row["error"] is None for row in body["results"])


# -----------------------------------------------------------------------------
# Model allowlist
# -----------------------------------------------------------------------------


def test_allowlist_defaults_to_every_supported_model(monkeypatch):
    monkeypatch.delenv("NEUROSCOPE_ALLOWED_MODELS", raising=False)
    assert main._resolve_allowed_models() == main.SUPPORTED_MODELS


def test_allowlist_can_be_narrowed_for_a_public_deploy(monkeypatch):
    monkeypatch.setenv("NEUROSCOPE_ALLOWED_MODELS", " gpt2-small ,")
    assert main._resolve_allowed_models() == frozenset({"gpt2-small"})


def test_allowlist_typo_fails_startup_instead_of_being_ignored(monkeypatch):
    monkeypatch.setenv("NEUROSCOPE_ALLOWED_MODELS", "gpt2-smal")
    with pytest.raises(RuntimeError, match="unsupported"):
        main._resolve_allowed_models()


def test_load_rejects_a_model_outside_the_allowlist(client, monkeypatch):
    monkeypatch.setattr(main, "ALLOWED_MODELS", frozenset({"gpt2-small"}))
    response = client.post(
        "/load", json={"model_name": "meta-llama/Llama-3.2-1B-Instruct"}
    )
    assert response.status_code == 422


# -----------------------------------------------------------------------------
# Concurrency: analyses are serialized, the health probe is not blocked
# -----------------------------------------------------------------------------


def test_health_answers_while_an_analysis_is_running(model, monkeypatch):
    started, release = threading.Event(), threading.Event()

    def slow_logit_lens(prompt):
        started.set()
        assert release.wait(timeout=20), "test never released the analysis"
        return {"prompt": prompt}

    monkeypatch.setattr(research, "logit_lens", slow_logit_lens)

    # One client, one event loop — the same shape as a single uvicorn worker.
    with TestClient(main.app) as shared:
        analysis = threading.Thread(
            target=lambda: shared.post("/logit-lens", json={"prompt": PROMPT})
        )
        analysis.start()
        try:
            assert started.wait(timeout=20), "analysis never started"

            health: List[int] = []
            probe = threading.Thread(
                target=lambda: health.append(shared.get("/").status_code)
            )
            probe.start()
            probe.join(timeout=5)
            answered_while_busy = health == [200]
        finally:
            release.set()
            analysis.join(timeout=20)

    # With blocking work inside `async def` endpoints the event loop is frozen
    # for the length of the analysis and this probe cannot be served.
    assert answered_while_busy, "health check was blocked behind a running analysis"


def test_two_analyses_never_run_at_the_same_time(model, monkeypatch):
    active = 0
    peak = 0
    guard = threading.Lock()
    both_queued = threading.Barrier(2, timeout=20)

    def instrumented(*_args, **_kwargs):
        nonlocal active, peak
        with guard:
            active += 1
            peak = max(peak, active)
        # Hold the model long enough that an unserialized second request
        # would overlap.
        threading.Event().wait(0.3)
        with guard:
            active -= 1
        return {"ok": True}

    monkeypatch.setattr(research, "logit_lens", instrumented)
    monkeypatch.setattr(research, "compute_pca_trajectories", instrumented)

    with TestClient(main.app) as shared:

        def call(endpoint: str) -> None:
            both_queued.wait()
            shared.post(endpoint, json={"prompt": PROMPT})

        threads = [
            threading.Thread(target=call, args=(endpoint,))
            for endpoint in ("/logit-lens", "/pca-trajectories")
        ]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=20)

    assert peak == 1, f"{peak} analyses held the model at once"
