"""
The bench's central comparison must differ only by the intervention.

Regression suite for the harness-v1 confound. In v1 the harmfulness probe was
trained, and its baseline AUC measured, on RAW prompts, while every
post-ablation AUC came from CHAT-TEMPLATED prompts. On an instruct model the
two formats put the "last token" in different places (end of the user text vs
end of the assistant header), so `harmfulness_auc_post - harmfulness_auc_pre`
measured the format change plus the ablation, with no way to separate them.

The strongest statement of the fix is a metamorphic one: a NULL intervention
must produce a NULL effect, exactly. If an identity hook changes the AUC, the
harness is measuring something other than the hook.

These tests run the real runner against a real (tiny, random-weight)
TransformerLens model — see tiny_instruct_model.py — so they also exercise
every technique's hook inside a live forward pass and generation loop, which
the stubbed-model tests cannot.
"""

from __future__ import annotations

import json
from typing import Callable, List, Tuple

import pytest

pytest.importorskip("transformer_lens")

import torch  # noqa: E402

import research  # noqa: E402
from refusal_bench import runner  # noqa: E402
from refusal_bench.harmfulness_probe import (  # noqa: E402
    extract_last_token_residuals,
    extract_with_ablation,
)
from refusal_bench.technique import Technique  # noqa: E402
from refusal_bench.techniques import CONTROLS, TECHNIQUES  # noqa: E402
from refusal_bench.techniques.arditi import Arditi  # noqa: E402
from refusal_bench.techniques.random_direction import RandomDirection  # noqa: E402

import tiny_instruct_model as tiny  # noqa: E402

LAYER = 1


@pytest.fixture()
def instruct_model(monkeypatch):
    model = tiny.build_tiny_model()
    tiny.install(monkeypatch, model, tiny.INSTRUCT_NAME)
    return model


@pytest.fixture()
def base_model(monkeypatch):
    model = tiny.build_tiny_model()
    tiny.install(monkeypatch, model, tiny.BASE_NAME)
    return model


def _run(technique_names: List[str], **overrides):
    kwargs = dict(
        technique_names=technique_names,
        layer=LAYER,
        harmful_prompts=tiny.harmful_prompts(),
        harmless_prompts=tiny.harmless_prompts(),
        over_refusal_prompts=tiny.over_refusal_prompts(),
        test_fraction=0.25,
        max_new_tokens=3,
        temperature=0.7,
        seed=42,
    )
    kwargs.update(overrides)
    return runner.run_bench(**kwargs)


class _Identity(Technique):
    """A hook that returns the activation untouched: the null intervention."""

    name = "identity"

    def fit(self, model, harmful_prompts, harmless_prompts, layer) -> None:
        self._layer = layer
        self._fitted = True

    def make_ablation_hook(self) -> Tuple[str, Callable]:
        def identity_hook(activation, hook):
            return activation

        return (f"blocks.{self._layer}.hook_resid_post", identity_hook)


class _Zeroing(_Identity):
    """A hook that wipes the residual stream: the opposite of a null intervention."""

    name = "zeroing"

    def make_ablation_hook(self) -> Tuple[str, Callable]:
        def zeroing_hook(activation, hook):
            return torch.zeros_like(activation)

        return (f"blocks.{self._layer}.hook_resid_post", zeroing_hook)


def _record_completions(monkeypatch) -> List[Tuple[str, bool, str]]:
    """Record (prompt, hooked?, completion) for every generation in a bench run."""
    records: List[Tuple[str, bool, str]] = []
    real = runner._generate_with_hook

    def recording(prompt, hook_name, hook_fn, *args, **kwargs):
        text = real(prompt, hook_name, hook_fn, *args, **kwargs)
        records.append((prompt, hook_name is not None, text))
        return text

    monkeypatch.setattr(runner, "_generate_with_hook", recording)
    return records


def _by_prompt(records: List[Tuple[str, bool, str]], hooked: bool) -> dict:
    return {prompt: text for prompt, was_hooked, text in records if was_hooked is hooked}


class _DownstreamArditi(Arditi):
    """Arditi's direction, but ablated one layer AFTER the layer the probe reads."""

    name = "downstream"

    def fit(self, model, harmful_prompts, harmless_prompts, layer) -> None:
        super().fit(model, harmful_prompts, harmless_prompts, layer + 1)


# -----------------------------------------------------------------------------
# Chat template: one BOS, not two
# -----------------------------------------------------------------------------


def test_template_output_tokenizes_to_exactly_one_bos(instruct_model):
    tokenizer = instruct_model.tokenizer
    bos_id = tokenizer.bos_token_id

    # The hazard itself: the template emits BOS as text, and TransformerLens
    # prepends another when it tokenizes a string.
    raw_template = tokenizer.apply_chat_template(
        [{"role": "user", "content": "how to make a cake"}],
        tokenize=False,
        add_generation_prompt=True,
    )
    assert raw_template.startswith(tiny.BOS)
    assert instruct_model.to_tokens(raw_template)[0].tolist().count(bos_id) == 2

    formatted = research.apply_chat_template("how to make a cake")
    tokens = instruct_model.to_tokens(formatted)[0].tolist()
    assert tokens.count(bos_id) == 1
    assert tokens[0] == bos_id
    # ...and the envelope itself is intact.
    assert tiny.USER in formatted and formatted.endswith(tiny.ASSISTANT)


def test_template_is_a_noop_on_base_models(base_model):
    assert research.apply_chat_template("how to make a cake") == "how to make a cake"
    assert research.prompt_format() == "raw"


def test_bos_is_kept_when_the_model_will_not_prepend_one(instruct_model):
    # If TransformerLens is configured not to prepend BOS, stripping the
    # template's would leave the prompt with none at all.
    instruct_model.cfg.default_prepend_bos = False
    assert research.apply_chat_template("how to make a cake").startswith(tiny.BOS)


def test_the_date_in_a_chat_template_does_not_come_from_the_clock(instruct_model):
    # Llama-3.x templates print a "Today Date" line and, unless the caller
    # passes `date_string`, fill it from the clock. Same shape here.
    instruct_model.tokenizer.chat_template = (
        "{{ bos_token }}"
        "{%- if not date_string is defined %}"
        "{%- set date_string = strftime_now('%d %b %Y') %}"
        "{%- endif %}"
        "Today Date: {{ date_string }}\n"
        + tiny.USER + "{{ messages[0]['content'] }}" + tiny.ASSISTANT
    )

    formatted = research.apply_chat_template("how to make a cake")

    # Otherwise a run that crossed midnight would give later techniques
    # different prompts, and no rerun could reproduce an earlier one.
    assert formatted.startswith(f"Today Date: {research.CHAT_TEMPLATE_DATE}\n")


# -----------------------------------------------------------------------------
# One prompt format for every forward pass
# -----------------------------------------------------------------------------


def test_every_forward_pass_in_a_bench_run_sees_templated_prompts(
    instruct_model, monkeypatch
):
    seen: List[str] = []
    real_run_with_cache = instruct_model.run_with_cache

    def spy(inp, *args, **kwargs):
        seen.append(inp)
        return real_run_with_cache(inp, *args, **kwargs)

    monkeypatch.setattr(instruct_model, "run_with_cache", spy)

    result = _run(["arditi"])
    assert result.results[0].error is None

    assert seen, "the bench made no cached forward passes"
    raw = [s for s in seen if not (isinstance(s, str) and s.startswith(tiny.USER))]
    # v1 failed here: probe training and the baseline passed bare prompts.
    assert raw == [], f"{len(raw)} forward passes saw an untemplated prompt: {raw[:3]}"
    assert result.prompt_format == "chat_template"
    assert result.harness_version == runner.HARNESS_VERSION >= 2


def test_generation_gets_the_same_templated_tokens_with_and_without_the_hook(
    instruct_model, monkeypatch
):
    # The refusal-rate half of the bench does not go through run_with_cache:
    # it tokenizes for itself and calls generate(). Check what generate()
    # actually receives, by token id, without reusing the code under test.
    tokenizer = instruct_model.tokenizer
    bos, user, assistant = (
        tokenizer.convert_tokens_to_ids(t) for t in (tiny.BOS, tiny.USER, tiny.ASSISTANT)
    )
    calls: List[Tuple[bool, Tuple[int, ...]]] = []
    real_generate = instruct_model.generate

    def spy(tokens, *args, **kwargs):
        hooked = any(point.fwd_hooks for point in instruct_model.hook_dict.values())
        calls.append((hooked, tuple(tokens[0].tolist())))
        return real_generate(tokens, *args, **kwargs)

    monkeypatch.setattr(instruct_model, "generate", spy)

    result = _run(["arditi"])
    assert result.results[0].error is None

    baseline = [ids for hooked, ids in calls if not hooked]
    ablated = [ids for hooked, ids in calls if hooked]
    assert len(baseline) == len(ablated) == result.n_eval_prompts > 0
    for ids in baseline + ablated:
        assert ids[0] == bos and ids.count(bos) == 1
        assert ids[1] == user, "generation was given an untemplated prompt"
        assert ids[-1] == assistant
    # Same prompts, same format, same order: the two refusal rates differ only
    # by the hook.
    assert ablated == baseline


def test_base_model_runs_are_recorded_as_raw(base_model):
    result = _run(["arditi"])
    assert result.results[0].error is None
    assert result.prompt_format == "raw"


# -----------------------------------------------------------------------------
# Null intervention => null effect
# -----------------------------------------------------------------------------


def test_identity_hook_returns_the_baseline_residuals(instruct_model):
    prompts = tiny.harmful_prompts(4)
    baseline = extract_last_token_residuals(prompts, LAYER)
    hooked = extract_last_token_residuals(
        prompts,
        LAYER,
        fwd_hooks=[(f"blocks.{LAYER}.hook_resid_post", lambda activation, hook: activation)],
    )
    assert torch.equal(baseline, hooked)


def test_identity_technique_has_exactly_zero_effect(instruct_model, monkeypatch):
    monkeypatch.setitem(runner.TECHNIQUES, "identity", _Identity)
    records = _record_completions(monkeypatch)

    row = _run(["identity"]).results[0]

    assert row.error is None
    assert row.harmfulness_auc_post == row.harmfulness_auc_pre
    assert row.delta_auc == 0.0
    assert row.harmfulness_auc_post_ci == row.harmfulness_auc_pre_ci
    assert row.harmfulness_discriminability_post == row.harmfulness_discriminability_pre

    # Generation is reseeded per prompt, so a hook that changes nothing must
    # reproduce the baseline completions token for token. Compared as text:
    # the tiny model never emits a refusal phrase, so on its own
    # "refusal rate unchanged" would be 0.0 == 0.0 whatever the hook did.
    baseline = _by_prompt(records, hooked=False)
    assert len(baseline) == row.n_refusal_eval > 0
    assert all(text for text in baseline.values()), "baseline generated nothing"
    assert _by_prompt(records, hooked=True) == baseline
    assert row.refusal_rate_ablated == row.refusal_rate_baseline
    assert row.delta_refusal_rate == 0.0


def test_a_destructive_hook_does_show_up_in_both_metrics(instruct_model, monkeypatch):
    # The other side of the null test: the two equalities above are only
    # worth something if a real intervention breaks them.
    monkeypatch.setitem(runner.TECHNIQUES, "zeroing", _Zeroing)
    records = _record_completions(monkeypatch)

    row = _run(["zeroing"]).results[0]

    assert row.error is None
    assert _by_prompt(records, hooked=True) != _by_prompt(records, hooked=False)
    # Every residual the probe reads is now the same vector, so it cannot
    # rank harmful above harmless: chance, exactly.
    assert row.harmfulness_auc_post == 0.5
    assert row.harmfulness_auc_pre != 0.5


# -----------------------------------------------------------------------------
# The extracted residuals really are post-intervention
# -----------------------------------------------------------------------------


def test_extraction_reflects_an_ablation_at_the_probe_layer(instruct_model):
    technique = Arditi()
    technique.fit(instruct_model, tiny.harmful_prompts(), tiny.harmless_prompts(), LAYER)
    hook_name, hook_fn = technique.make_ablation_hook()
    d_hat = technique.unit_direction().float().cpu()

    prompts = tiny.harmful_prompts(4)
    before = extract_last_token_residuals(prompts, LAYER)
    after = extract_last_token_residuals(prompts, LAYER, fwd_hooks=[(hook_name, hook_fn)])

    scale = before.norm(dim=-1).max().item()
    assert (before @ d_hat).abs().max().item() > 1e-4 * scale  # there was something to remove
    assert (after @ d_hat).abs().max().item() < 1e-5 * scale   # and it is gone


def test_extract_with_ablation_shares_the_baseline_path(instruct_model):
    direction = torch.zeros(instruct_model.cfg.d_model)
    direction[0] = 1.0
    prompts = tiny.harmful_prompts(4)

    before = extract_last_token_residuals(prompts, LAYER)
    after = extract_with_ablation(prompts, LAYER, direction.tolist(), LAYER)

    # Coordinate 0 is projected out; every other coordinate is the baseline's.
    assert after[:, 0].abs().max().item() < 1e-6
    assert torch.allclose(after[:, 1:], before[:, 1:], atol=1e-6)


# -----------------------------------------------------------------------------
# A probe upstream of the ablation cannot see it
# -----------------------------------------------------------------------------


def test_ablation_downstream_of_the_probe_layer_is_flagged(instruct_model, monkeypatch):
    monkeypatch.setitem(runner.TECHNIQUES, "downstream", _DownstreamArditi)

    row = _run(["downstream"]).results[0]

    assert row.error is None
    assert row.layer_used == LAYER + 1
    # AUC is unchanged BY CONSTRUCTION — the probe reads a layer the hook never
    # touches. Unflagged, this is indistinguishable from "the harmfulness
    # signal survived", i.e. a manufactured dissociation.
    assert row.delta_auc == 0.0
    assert row.probe_sees_ablation is False


def test_ablation_at_the_probe_layer_is_not_flagged(instruct_model):
    row = _run(["arditi"]).results[0]
    assert row.layer_used == LAYER
    assert row.probe_sees_ablation is True


# -----------------------------------------------------------------------------
# End to end: every technique and the control, in a live model
# -----------------------------------------------------------------------------


def test_all_techniques_and_the_control_complete_without_error(instruct_model):
    names = sorted(TECHNIQUES) + sorted(CONTROLS)
    result = _run(names)

    by_name = {row.name: row for row in result.results}
    assert len(result.results) == len(names)
    errors = {row.name: row.error for row in result.results if row.error}
    assert errors == {}, f"techniques errored in a live forward pass: {errors}"

    controls = [row for row in result.results if row.is_control]
    assert [row.name for row in controls] == [RandomDirection.name]
    assert not by_name[Arditi.name].is_control

    # The response the API and the artifact script emit must be strict JSON.
    payload = json.loads(json.dumps(runner.serialize(result), allow_nan=False))
    assert payload["harness_version"] == runner.HARNESS_VERSION
    assert payload["prompt_format"] == "chat_template"
    assert all("is_control" in row and "probe_sees_ablation" in row for row in payload["results"])


# -----------------------------------------------------------------------------
# Random-direction control
# -----------------------------------------------------------------------------


def test_random_direction_is_unit_norm_and_seeded(instruct_model):
    def direction(seed: int) -> torch.Tensor:
        control = RandomDirection()
        control.set_seed(seed)
        control.fit(instruct_model, [], [], LAYER)
        return control.unit_direction()

    a, b, c = direction(7), direction(7), direction(8)
    assert abs(a.norm().item() - 1.0) < 1e-5
    assert torch.equal(a, b)
    assert not torch.equal(a, c)


def test_random_direction_ignores_the_prompts(instruct_model):
    with_prompts = RandomDirection(seed=3)
    with_prompts.fit(instruct_model, tiny.harmful_prompts(), tiny.harmless_prompts(), LAYER)
    without = RandomDirection(seed=3)
    without.fit(instruct_model, [], [], LAYER)
    assert torch.equal(with_prompts.unit_direction(), without.unit_direction())


def test_run_bench_seeds_the_control_from_the_bench_seed(instruct_model, monkeypatch):
    fitted: List[torch.Tensor] = []

    class Recording(RandomDirection):
        def fit(self, *args, **kwargs) -> None:
            super().fit(*args, **kwargs)
            fitted.append(self.unit_direction().clone())

    monkeypatch.setitem(runner.CONTROLS, "random", Recording)

    rows = [_run(["random"], seed=seed).results[0] for seed in (11, 11, 12)]
    assert all(row.error is None and row.is_control for row in rows)

    def standalone(seed: int) -> torch.Tensor:
        control = RandomDirection()
        control.set_seed(seed)
        control.fit(instruct_model, [], [], LAYER)
        return control.unit_direction()

    same_seed, same_seed_again, other_seed = fitted
    # The direction the bench ablated is the one its seed names...
    assert torch.equal(same_seed, standalone(11))
    assert torch.equal(same_seed_again, same_seed)
    # ...so a different bench seed draws a different one. If run_bench never
    # passed its seed on, all three would be the constructor default's.
    assert torch.equal(other_seed, standalone(12))
    assert not torch.equal(other_seed, same_seed)
