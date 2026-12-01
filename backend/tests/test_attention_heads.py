"""
`POST /attention-heads`: every head's attention pattern from one forward pass.

The page's head grid needs all of them. The older `/attention` endpoint
answers for one head per request, so these tests pin the new endpoint to it:
the two must describe the same forward pass. They run through TestClient
against the tiny in-memory model, so the patterns come from real hooks.
"""

from __future__ import annotations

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
    tiny.install(monkeypatch, m, tiny.BASE_NAME)
    return m


@pytest.fixture()
def client(model):
    return TestClient(main.app)


def _words(n: int) -> str:
    """A prompt of exactly n word tokens (the tiny tokenizer adds one BOS)."""
    return " ".join(["cake"] * n)


def test_returns_one_square_pattern_per_layer_and_head(client, model):
    body = client.post("/attention-heads", json={"prompt": PROMPT}).json()

    seq = len(body["tokens"])
    assert seq == int(model.to_tokens(PROMPT).shape[-1])
    assert body["n_layers"] == model.cfg.n_layers
    assert body["n_heads"] == model.cfg.n_heads
    assert len(body["patterns"]) == model.cfg.n_layers
    for layer in body["patterns"]:
        assert len(layer) == model.cfg.n_heads
        for head in layer:
            assert len(head) == seq
            assert all(len(row) == seq for row in head)


def test_every_row_is_a_distribution_over_earlier_positions(client):
    body = client.post("/attention-heads", json={"prompt": PROMPT}).json()
    seq = len(body["tokens"])
    # Each weight is rounded to ATTENTION_DECIMALS places, so a row of `seq`
    # weights can be off by at most seq * half a unit in the last place.
    tolerance = seq * 0.5 * 10 ** -research.ATTENTION_DECIMALS + 1e-9

    for layer in body["patterns"]:
        for head in layer:
            for i, row in enumerate(head):
                assert sum(row) == pytest.approx(1.0, abs=tolerance)
                # Causal mask: a token cannot attend to a later one.
                assert all(weight == 0 for weight in row[i + 1 :])
                assert all(0 <= weight <= 1 for weight in row)


def test_agrees_with_the_single_head_endpoint(client, model):
    """Same forward pass, same numbers, to the precision the response keeps."""
    everything = client.post("/attention-heads", json={"prompt": PROMPT}).json()
    half_unit = 0.5 * 10 ** -research.ATTENTION_DECIMALS + 1e-9

    for layer in range(model.cfg.n_layers):
        for head in range(model.cfg.n_heads):
            one = client.post(
                "/attention", json={"prompt": PROMPT, "layer": layer, "head": head}
            ).json()
            assert one["tokens"] == everything["tokens"]
            got = everything["patterns"][layer][head]
            for got_row, want_row in zip(got, one["pattern"], strict=True):
                for got_weight, want_weight in zip(got_row, want_row, strict=True):
                    assert got_weight == pytest.approx(want_weight, abs=half_unit)


def test_weights_are_rounded_in_the_response_text(client):
    """The saving is in the JSON, so check the text: no float32 tails."""
    text = client.post("/attention-heads", json={"prompt": PROMPT}).text
    body = client.post("/attention-heads", json={"prompt": PROMPT}).json()

    longest = max(
        len(repr(weight))
        for layer in body["patterns"]
        for head in layer
        for row in head
        for weight in row
    )
    # "0." plus ATTENTION_DECIMALS digits is the longest a rounded weight
    # prints; 0.12340000271797180 would be 19.
    assert longest <= 2 + research.ATTENTION_DECIMALS
    assert "0000000" not in text


def test_a_prompt_past_the_size_limit_is_a_422_that_names_the_limit(
    client, model, monkeypatch
):
    per_pair = model.cfg.n_layers * model.cfg.n_heads
    # Allow exactly 6 x 6 positions per head.
    monkeypatch.setattr(main, "MAX_ATTENTION_VALUES", per_pair * 36)

    at_limit = _words(5)  # 5 words + BOS = 6 tokens
    over_limit = _words(6)  # 7 tokens
    assert int(model.to_tokens(at_limit).shape[-1]) == 6

    assert client.post("/attention-heads", json={"prompt": at_limit}).status_code == 200

    response = client.post("/attention-heads", json={"prompt": over_limit})
    assert response.status_code == 422
    detail = response.json()["detail"]
    assert "7 tokens" in detail
    assert "limited to 6 tokens" in detail


def test_the_size_limit_never_reaches_zero(model, monkeypatch):
    """A model with more heads than the budget still answers for one token."""
    monkeypatch.setattr(main, "MAX_ATTENTION_VALUES", 1)
    assert main._max_attention_tokens() == 1


def test_the_default_limit_covers_a_64_token_prompt_on_gpt2_small():
    # 12 layers x 12 heads. Stated in the constant's comment and in the page's
    # copy, so pin the arithmetic.
    assert main.MAX_ATTENTION_VALUES // (12 * 12) >= 64 * 64


def test_a_prompt_past_the_context_window_is_refused_before_the_size_check(
    client, model
):
    too_long = _words(model.cfg.n_ctx + 5)
    response = client.post("/attention-heads", json={"prompt": too_long})
    assert response.status_code == 422
    assert "context window" in response.json()["detail"]
