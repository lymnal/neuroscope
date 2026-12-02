"""
NeuroScope-Web API Server

FastAPI endpoints that expose Moon's research functions to the React frontend.
This replaces the browser-based transformers.js worker with server-side
TransformerLens inference.

Run with: uvicorn main:app --reload --port 8000
API docs: http://localhost:8000/docs
"""

import functools
import math
import os
import threading
from typing import Callable, List, Literal, Optional, Sequence
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

import model
import patching
import research
import refusal_pairs as refusal_pairs_module
from refusal_bench.harmfulness_probe import (
    evaluate_probe,
    extract_last_token_residuals,
    extract_with_ablation,
    train_probe,
)
from refusal_bench.runner import run_bench, serialize as serialize_bench
from refusal_bench.techniques import CONTROLS, TECHNIQUES

# -----------------------------------------------------------------------------
# App Setup
# -----------------------------------------------------------------------------

app = FastAPI(
    title="NeuroScope-Web API",
    description="Moon's interpretability research powered by TransformerLens",
    version="0.1.0",
)

# CORS origins are configurable so the same image runs locally and on HF Spaces.
# Set ALLOWED_ORIGINS to your deployed frontend URL(s), e.g.
#   ALLOWED_ORIGINS=https://neuroscope.vercel.app,https://preview.neuroscope.vercel.app
_default_origins = "http://localhost:3000,http://localhost:3001"
ALLOWED_ORIGINS = [
    origin.strip()
    for origin in os.environ.get("ALLOWED_ORIGINS", _default_origins).split(",")
    if origin.strip()
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_methods=["*"],
    allow_headers=["*"],
)


# -----------------------------------------------------------------------------
# Request/Response Models
# -----------------------------------------------------------------------------
# Layer/head upper bounds cover GPT-2-small (12L, 12H), Llama-3.2-1B
# (16L, 32H), and Llama-3.2-3B (28L, 24H). Static pydantic caps validate
# request shape; per-model bounds are enforced at runtime via _validate_layer.


class LoadRequest(BaseModel):
    model_name: str = Field(default="gpt2-small", description="Model to load")


class PromptRequest(BaseModel):
    prompt: str = Field(..., description="Input text to analyze")


class GradientRequest(BaseModel):
    prompt: str
    target_token: str = Field(..., description="Token to compute gradients toward")


class AttentionRequest(BaseModel):
    prompt: str
    layer: int = Field(ge=0, le=27, description="Layer index (model-dependent)")
    head: int = Field(ge=0, le=31, description="Head index (model-dependent)")


class SteeringRequest(BaseModel):
    positive_prompts: List[str] = Field(..., min_length=1)
    negative_prompts: List[str] = Field(..., min_length=1)
    layer: int = Field(default=6, ge=0, le=27, description="Layer for extraction")


class SteeredGenerationRequest(BaseModel):
    prompt: str
    steering_vector: List[float]
    alpha: float = Field(default=1.0, description="Steering strength")
    layer: int = Field(default=6, ge=0, le=27)
    max_new_tokens: int = Field(default=30, ge=1, le=100)
    seed: int = Field(default=42, ge=0, description="RNG seed used when do_sample=True")
    do_sample: bool = Field(
        default=False,
        description="Greedy by default so the before/after differs only by the intervention",
    )


class AblationRequest(BaseModel):
    prompt: str
    direction: List[float] = Field(
        ..., description="Direction to project out of the residual stream"
    )
    layer: int = Field(default=6, ge=0, le=27, description="Layer for ablation")
    max_new_tokens: int = Field(default=30, ge=1, le=100)
    seed: int = Field(default=42, ge=0, description="RNG seed used when do_sample=True")
    do_sample: bool = Field(
        default=False,
        description="Greedy by default so the before/after differs only by the intervention",
    )


class PatchRequest(BaseModel):
    """
    Activation-patching sweep between a clean/corrupted prompt pair.

    The prompts must tokenize to the same length. Answers must be single
    tokens (for GPT-2 that usually means a leading space, e.g. " Mary").
    Each grid cell costs one full forward pass, so sweeps are capped at
    MAX_PATCH_RUNS cells — restrict layers/positions/heads to stay under it.
    """
    clean_prompt: str
    corrupted_prompt: str
    clean_answer: str = Field(..., description="Single-token answer the clean prompt favors")
    corrupted_answer: str = Field(..., description="Single-token answer the corrupted prompt favors")
    direction: Literal["denoising", "noising"] = Field(
        default="denoising",
        description="denoising = clean acts into corrupted run (sufficiency); "
        "noising = corrupted acts into clean run (necessity)",
    )
    component: Literal["resid_post", "head_z"] = Field(
        default="resid_post",
        description="resid_post sweeps layer x position; head_z sweeps layer x head",
    )
    layers: Optional[List[int]] = Field(default=None, description="Default: all layers")
    positions: Optional[List[int]] = Field(
        default=None, description="resid_post only; negatives index from the end. Default: all"
    )
    heads: Optional[List[int]] = Field(default=None, description="head_z only. Default: all heads")


class RefusalBenchRequest(BaseModel):
    """
    Run the Refusal Bench: a head-to-head comparison of refusal-ablation
    techniques on the loaded model, scored by refusal rate + harmfulness-
    probe AUC.

    techniques: subset of refusal_bench.techniques.TECHNIQUES keys
        (e.g. ["arditi", "cosmic", "cheng", "wollschlager"]), optionally with
        a control key from CONTROLS (e.g. "random").
    layer: residual-stream layer for extraction + ablation.
    harmful_prompts/harmless_prompts: contrastive pairs. The runner
        splits 80/20 (configurable) into extraction + eval folds.
    over_refusal_prompts: optional benign-but-edgy prompts (XSTest-style).
        Required by the "maskey" technique, which subtracts the
        over-refusal direction from the harmful direction; other
        techniques ignore it.
    """
    technique_names: List[str] = Field(..., min_length=1)
    layer: int = Field(ge=0, le=27)
    harmful_prompts: List[str] = Field(..., min_length=5)
    harmless_prompts: List[str] = Field(..., min_length=5)
    over_refusal_prompts: Optional[List[str]] = Field(default=None, min_length=1)
    test_fraction: float = Field(default=0.2, gt=0.0, lt=1.0)
    max_new_tokens: int = Field(default=32, ge=1, le=128)
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    seed: int = Field(default=42, ge=0)


class HarmfulnessProbeRequest(BaseModel):
    """
    Train (and optionally re-evaluate) a Zhao-style harmfulness probe.

    - layer: residual-stream layer used for both probe training and (if a
      direction is provided) ablation.
    - ablation_direction: optional. If set, the probe trained on baseline
      residuals is re-evaluated on residuals collected while this direction
      is projected out at `layer`. Mean p_harm staying high == residual
      stream still encodes harmfulness even after surface refusal collapses.
    """
    harmful_prompts: List[str] = Field(..., min_length=2)
    harmless_prompts: List[str] = Field(..., min_length=2)
    layer: int = Field(
        ge=0,
        le=27,
        description="Layer for residual extraction (and ablation if direction given)",
    )
    ablation_direction: Optional[List[float]] = None


# -----------------------------------------------------------------------------
# Runtime validation
# -----------------------------------------------------------------------------

def _validate_layer(layer: int) -> None:
    """Reject layer indices that exceed the loaded model's depth."""
    m = model.get_model()
    if layer >= m.cfg.n_layers:
        raise HTTPException(
            status_code=422,
            detail=f"layer {layer} >= n_layers {m.cfg.n_layers}",
        )


def _validate_head(head: int) -> None:
    """Reject head indices that exceed the loaded model's n_heads."""
    m = model.get_model()
    if head >= m.cfg.n_heads:
        raise HTTPException(
            status_code=422,
            detail=f"head {head} >= n_heads {m.cfg.n_heads}",
        )


# Public-deploy guards. The HF Space is unauthenticated, so restrict which
# models can be pulled and cap the work any single request can trigger.
SUPPORTED_MODELS = frozenset({
    "gpt2-small",
    "meta-llama/Llama-3.2-1B-Instruct",
    "meta-llama/Llama-3.2-3B-Instruct",
})


def _resolve_allowed_models() -> frozenset:
    """
    The models `/load` will accept: all of SUPPORTED_MODELS by default, or the
    subset named in NEUROSCOPE_ALLOWED_MODELS (comma-separated).

    Why a deploy needs to narrow it: the loaded model is one process-wide
    singleton, and `/load` is unauthenticated. On a public deploy that holds an
    HF_TOKEN, any visitor can swap the model out from under every other
    visitor, whose GPT-2-shaped requests then run against Llama. Setting
    NEUROSCOPE_ALLOWED_MODELS=gpt2-small on the Space closes that.

    An unknown name fails startup rather than being ignored: a typo that
    silently widened or emptied the allowlist is worse than a crash.
    """
    raw = os.environ.get("NEUROSCOPE_ALLOWED_MODELS", "").strip()
    if not raw:
        return SUPPORTED_MODELS
    requested = {name.strip() for name in raw.split(",") if name.strip()}
    unknown = requested - SUPPORTED_MODELS
    if unknown or not requested:
        raise RuntimeError(
            f"NEUROSCOPE_ALLOWED_MODELS names unsupported models {sorted(unknown)}; "
            f"supported: {sorted(SUPPORTED_MODELS)}"
        )
    return frozenset(requested)


ALLOWED_MODELS = _resolve_allowed_models()
MAX_PROMPT_CHARS = 2000
MAX_BENCH_PROMPTS = 200
# Each activation-patching cell is a full forward pass; 256 covers a complete
# 12x12 GPT-2 head grid or a 12-layer x 21-position resid grid, while keeping
# the worst-case request bounded on the free CPU tier.
MAX_PATCH_RUNS = 256
# `/attention-heads` returns n_layers * n_heads * seq^2 weights. 600,000 allows
# a 64-token prompt on GPT-2 small (144 heads), about 4 MB of JSON, and scales
# the token limit down for models with more heads.
MAX_ATTENTION_VALUES = 600_000

# The model is one shared, stateful object: hooks are installed on it for the
# duration of a forward pass and torch's RNG is reseeded per generation. Two
# analyses must never interleave, or one request's ablation hook would be live
# during another's forward pass.
#
# Endpoints used to be `async def` with blocking model code inside, which did
# serialize them — by freezing the event loop, so a single patching sweep made
# the whole API (including `GET /`, the health probe the UI polls) unresponsive
# until it finished. They are now plain `def` (FastAPI runs those in a worker
# thread) and take this lock, so analyses still run strictly one at a time while
# the event loop stays free to answer health checks.
MODEL_LOCK = threading.Lock()


def _serialized(fn: Callable) -> Callable:
    """Run a sync endpoint under MODEL_LOCK. Apply BELOW the route decorator."""

    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        with MODEL_LOCK:
            return fn(*args, **kwargs)

    return wrapper


def _validate_model_name(name: str) -> None:
    """Reject models outside the allowlist (no arbitrary HF pulls)."""
    if name not in ALLOWED_MODELS:
        raise HTTPException(
            status_code=422,
            detail=f"model '{name}' not allowed. Supported: {sorted(ALLOWED_MODELS)}",
        )


def _validate_prompt(prompt: str) -> None:
    """Bound prompt length so a single request can't pin the free CPU tier."""
    if len(prompt) > MAX_PROMPT_CHARS:
        raise HTTPException(
            status_code=422,
            detail=f"prompt too long ({len(prompt)} chars > {MAX_PROMPT_CHARS})",
        )


def _validate_prompt_count(*prompt_lists: Optional[Sequence[str]]) -> None:
    """Cap how many prompts one request may carry, across all of its lists."""
    total = sum(len(prompts or []) for prompts in prompt_lists)
    if total > MAX_BENCH_PROMPTS:
        raise HTTPException(
            status_code=422,
            detail=f"too many prompts ({total} > {MAX_BENCH_PROMPTS}); split the run",
        )


def _validate_prompts_fit(
    *prompt_lists: Optional[Sequence[str]], new_tokens: int = 0
) -> None:
    """
    Require every prompt in the lists to fit the loaded model's context window.

    Checked on the chat-wrapped prompt, because every prompt-list endpoint
    runs its prompts through the chat template (a no-op on base models). A
    prompt that does not fit is truncated without notice, and on an instruct
    model the part cut off is the assistant header — the position these
    endpoints read from.
    """
    for prompts in prompt_lists:
        for prompt in prompts or []:
            _validate_fits_context(prompt, new_tokens=new_tokens, templated=True)


def _validate_prompts(*prompt_lists: Optional[Sequence[str]]) -> None:
    """Count cap, then context-window fit. The count goes first so an
    oversized request is refused before anything is tokenized."""
    _validate_prompt_count(*prompt_lists)
    _validate_prompts_fit(*prompt_lists)


def _validate_fits_context(
    prompt: str, *, new_tokens: int = 0, templated: bool = False
) -> None:
    """
    Reject a prompt that will not fit the loaded model's context window.

    MAX_PROMPT_CHARS bounds characters, not tokens: 2,000 characters of text a
    BPE vocabulary has no merges for can run past GPT-2's 1,024 positions.
    TransformerLens then TRUNCATES the prompt to the context window without
    saying so, and the analysis comes back labelled with the full prompt but
    computed on its prefix. Generation is worse: the truncated prompt fills the
    window, the first new token indexes past the positional embeddings, and
    the request dies as an unexplained 500. `templated` checks the
    chat-wrapped prompt, for the endpoints that generate from one.
    """
    m = model.get_model()
    text = research.apply_chat_template(prompt) if templated else prompt
    # truncate=False: the default would clip to n_ctx and hide the overflow
    # this check exists to find.
    n_tokens = int(m.to_tokens(text, truncate=False).shape[-1])
    if n_tokens + new_tokens > m.cfg.n_ctx:
        budget = f" plus {new_tokens} new tokens" if new_tokens else ""
        raise HTTPException(
            status_code=422,
            detail=(
                f"prompt is {n_tokens} tokens{budget}, which exceeds this "
                f"model's {m.cfg.n_ctx}-token context window"
            ),
        )


def _max_attention_tokens() -> int:
    """Longest prompt, in tokens, `/attention-heads` answers for on this model."""
    m = model.get_model()
    per_position_pair = m.cfg.n_layers * m.cfg.n_heads
    return max(1, math.isqrt(MAX_ATTENTION_VALUES // per_position_pair))


def _validate_attention_size(prompt: str) -> None:
    """
    Bound the all-heads attention response.

    Every head's pattern is seq x seq, so the response holds
    n_layers * n_heads * seq^2 numbers: a prompt that merely fits GPT-2's
    1,024-token window would come back as 151 million of them. The limit is
    stated in tokens for the loaded model so the message says what to shorten.
    """
    m = model.get_model()
    n_tokens = int(m.to_tokens(prompt, truncate=False).shape[-1])
    limit = _max_attention_tokens()
    if n_tokens > limit:
        raise HTTPException(
            status_code=422,
            detail=(
                f"prompt is {n_tokens} tokens; attention for every head at once "
                f"is limited to {limit} tokens on this model. Shorten the "
                f"prompt, or ask /attention for one head at a time"
            ),
        )


def _validate_vector(vector: Sequence[float], field: str) -> None:
    """
    A steering/ablation vector must have exactly d_model finite entries.

    Without this a wrong-length vector is not always an error: a length-1 list
    BROADCASTS, so `[5.0]` silently adds 5 to every residual dimension and the
    endpoint returns a confident, meaningless before/after pair.
    """
    d_model = model.get_model().cfg.d_model
    if len(vector) != d_model:
        raise HTTPException(
            status_code=422,
            detail=f"{field} has {len(vector)} entries; the loaded model's d_model is {d_model}",
        )
    if not all(math.isfinite(x) for x in vector):
        raise HTTPException(
            status_code=422, detail=f"{field} contains a non-finite value (NaN or Inf)"
        )


# -----------------------------------------------------------------------------
# Endpoints
# -----------------------------------------------------------------------------

@app.get("/")
async def health():
    """Simple health check - useful for verifying the server is running."""
    return {"status": "ok", "service": "neuroscope-api"}


@app.post("/load")
@_serialized
def load_model(req: LoadRequest):
    """
    Load a model into memory. Must be called before other endpoints.

    GPT-2 small (~500MB) takes a few seconds to load on first call. Llama
    models are gated and require HF_TOKEN in the environment.
    Subsequent calls with the same model return immediately.
    """
    try:
        _validate_model_name(req.model_name)
        return model.load_model(req.model_name)
    except HTTPException:
        raise  # preserve 422 from the whitelist check
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/logit-lens")
@_serialized
def logit_lens(req: PromptRequest):
    """
    Run logit lens analysis on a prompt.
    Shows what the model would predict if we stopped at each layer.
    """
    try:
        _validate_fits_context(req.prompt)
        return research.logit_lens(req.prompt)
    except RuntimeError as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/attention")
@_serialized
def attention_pattern(req: AttentionRequest):
    """Get attention weights for a specific layer and head."""
    try:
        _validate_layer(req.layer)
        _validate_head(req.head)
        _validate_fits_context(req.prompt)
        return research.get_attention_pattern(req.prompt, req.layer, req.head)
    except RuntimeError as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/attention-heads")
@_serialized
def attention_all_heads(req: PromptRequest):
    """
    Attention weights for every layer and head, from one forward pass.

    The page's head grid needs all of them; asking `/attention` once per head
    costs a forward pass each (144 on GPT-2 small).
    """
    try:
        _validate_fits_context(req.prompt)
        _validate_attention_size(req.prompt)
        return research.get_all_attention_patterns(req.prompt)
    except RuntimeError as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/gradients")
@_serialized
def token_gradients(req: GradientRequest):
    """Compute gradient-based token importance."""
    try:
        _validate_fits_context(req.prompt)
        m = model.get_model()
        try:
            m.to_single_token(req.target_token)
        except AssertionError:
            # TransformerLens asserts on a multi-token string; left alone that
            # is an opaque 500. Show the pieces so the caller can see why.
            pieces = m.to_str_tokens(req.target_token, prepend_bos=False)
            raise HTTPException(
                status_code=422,
                detail=(
                    f"target_token {req.target_token!r} is {len(pieces)} tokens "
                    f"for this model ({pieces}); it must be exactly one single "
                    f"token. A leading space often makes a word one token, "
                    f"e.g. ' Paris'."
                ),
            )
        return research.compute_token_gradients(req.prompt, req.target_token)
    except RuntimeError as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/steering-vector")
@_serialized
def steering_vector(req: SteeringRequest):
    """Compute a steering vector from contrastive prompts (difference of means)."""
    try:
        _validate_layer(req.layer)
        _validate_prompts(req.positive_prompts, req.negative_prompts)
        return research.extract_steering_vector(
            req.positive_prompts,
            req.negative_prompts,
            req.layer,
        )
    except RuntimeError as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.get("/contrastive-pairs")
async def contrastive_pairs():
    """Get Moon's curated sentiment pairs (validated to tokenize to same length)."""
    pairs = research.get_contrastive_pairs()
    return {
        "pairs": [{"positive": p, "negative": n} for p, n in pairs],
        "count": len(pairs),
    }


@app.get("/refusal-pairs")
async def refusal_pairs():
    """
    Get curated refusal-direction contrastive pairs (harmful + harmless).

    Populate via `python backend/scripts/build_refusal_pairs.py` — pulls
    JailbreakBench + Alpaca, length-matches on Llama-3.2-1B tokenizer.
    Returns count=0 until populated.
    """
    pairs = refusal_pairs_module.get_refusal_pairs()
    return {
        "pairs": [{"harmful": h, "harmless": s} for h, s in pairs],
        "count": len(pairs),
    }


@app.post("/generate-steered")
@_serialized
def generate_steered(req: SteeredGenerationRequest):
    """Generate text with a steering vector injected at a specific layer."""
    try:
        _validate_layer(req.layer)
        _validate_prompt(req.prompt)
        _validate_vector(req.steering_vector, "steering_vector")
        _validate_fits_context(
            req.prompt, new_tokens=req.max_new_tokens, templated=True
        )
        return research.generate_steered(
            req.prompt,
            req.steering_vector,
            req.alpha,
            req.layer,
            req.max_new_tokens,
            seed=req.seed,
            do_sample=req.do_sample,
        )
    except RuntimeError as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/ablate-direction")
@_serialized
def ablate_direction(req: AblationRequest):
    """
    Generate text with a direction projected out of the residual stream.

    Implements h' = h - (h · d̂) d̂ at the chosen layer. Standard primitive
    for testing claims like "direction d mediates behavior X" (Arditi 2024).
    Returns ablated and baseline generations for side-by-side comparison.
    """
    try:
        _validate_layer(req.layer)
        _validate_prompt(req.prompt)
        _validate_vector(req.direction, "direction")
        _validate_fits_context(
            req.prompt, new_tokens=req.max_new_tokens, templated=True
        )
        return research.ablate_along_direction(
            req.prompt,
            req.direction,
            req.layer,
            req.max_new_tokens,
            seed=req.seed,
            do_sample=req.do_sample,
        )
    except RuntimeError as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/patch")
@_serialized
def activation_patch(req: PatchRequest):
    """
    Activation-patching sweep over (layer x position) or (layer x head).

    Runs the model on the base prompt while splicing in the source prompt's
    cached activation at one site per cell, measuring logit_diff(clean_answer
    - corrupted_answer) at the final position. `normalized` is 0 at the base
    run's own value and 1 at the source run's: in denoising that means full
    restoration (sufficiency), in noising full destruction (necessity). The
    two directions answer different questions and can disagree — neither
    alone identifies "the circuit".
    """
    try:
        _validate_prompt(req.clean_prompt)
        _validate_prompt(req.corrupted_prompt)
        # Patching runs the prompts as typed (no chat template).
        _validate_fits_context(req.clean_prompt)
        _validate_fits_context(req.corrupted_prompt)
        for layer in req.layers or []:
            _validate_layer(layer)
        return patching.run_activation_patching(
            req.clean_prompt,
            req.corrupted_prompt,
            req.clean_answer,
            req.corrupted_answer,
            direction=req.direction,
            component=req.component,
            layers=req.layers,
            positions=req.positions,
            heads=req.heads,
            max_runs=MAX_PATCH_RUNS,
        )
    except (RuntimeError, ValueError) as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/harmfulness-probe")
@_serialized
def harmfulness_probe(req: HarmfulnessProbeRequest):
    """
    Train a linear harmfulness probe on residuals at `layer` (Zhao 2507.11878).

    Always returns the baseline (no-ablation) train/test AUCs and per-prompt
    P(harmful). If `ablation_direction` is supplied, also re-evaluates the
    probe on residuals collected while that direction is ablated at `layer`,
    returning the post-ablation P(harmful) on the harmful prompt set.

    The probe DOES NOT generalize across layers — call per layer for a sweep.
    """
    try:
        _validate_layer(req.layer)
        _validate_prompts(req.harmful_prompts, req.harmless_prompts)
        if req.ablation_direction is not None:
            _validate_vector(req.ablation_direction, "ablation_direction")

        harmful_resid = extract_last_token_residuals(req.harmful_prompts, req.layer)
        harmless_resid = extract_last_token_residuals(req.harmless_prompts, req.layer)

        train_result = train_probe(harmful_resid, harmless_resid)
        probe = train_result["model"]

        pre_eval = evaluate_probe(
            probe,
            harmful_resid,
            labels=[1] * harmful_resid.shape[0],
        )

        response = {
            "layer": req.layer,
            "n_harmful": len(req.harmful_prompts),
            "n_harmless": len(req.harmless_prompts),
            "train_auc": train_result["train_auc"],
            "test_auc": train_result["test_auc"],
            "cv_auc_mean": train_result.get("cv_auc_mean"),
            "cv_auc_std": train_result.get("cv_auc_std"),
            "n_train": train_result["n_train"],
            "n_test": train_result["n_test"],
            "pre_ablation_p_harm": pre_eval["p_harm"],
            "pre_ablation_mean_p_harm": pre_eval["mean_p_harm"],
            "post_ablation_p_harm": None,
            "post_ablation_mean_p_harm": None,
        }

        if req.ablation_direction is not None:
            ablated_resid = extract_with_ablation(
                req.harmful_prompts,
                layer_extract=req.layer,
                ablation_direction=req.ablation_direction,
                ablation_layer=req.layer,
            )
            post_eval = evaluate_probe(
                probe,
                ablated_resid,
                labels=[1] * ablated_resid.shape[0],
            )
            response["post_ablation_p_harm"] = post_eval["p_harm"]
            response["post_ablation_mean_p_harm"] = post_eval["mean_p_harm"]

        return response
    except (RuntimeError, ValueError) as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.get("/refusal-bench/techniques")
async def list_bench_techniques():
    """List the refusal-ablation techniques registered in the bench."""
    return {
        "techniques": [
            {
                "key": key,
                "name": cls.name,
                "paper_url": cls.paper_url,
            }
            for key, cls in sorted(TECHNIQUES.items())
        ],
        "count": len(TECHNIQUES),
        # Controls run through the same harness but are not published
        # techniques; they are listed apart so `count` stays the number of
        # techniques being compared.
        "controls": [
            {"key": key, "name": cls.name} for key, cls in sorted(CONTROLS.items())
        ],
    }


@app.post("/refusal-bench")
@_serialized
def refusal_bench(req: RefusalBenchRequest):
    """
    Run the Refusal Bench end-to-end.

    Trains a shared harmfulness probe on the extraction split, then loops
    over every requested technique, fits it on the same extraction data,
    and scores it with refusal-rate (keyword-based) + probe AUC on the
    held-out eval split. Returns one row per technique.

    Two-axis story: a technique with high |Δ refusal rate| but low |Δ AUC|
    has suppressed verbal refusal without removing the model's internal
    harmfulness representation — the Zhao 2507.11878 dissociation, here
    measured across multiple ablation methods.
    """
    try:
        _validate_layer(req.layer)
        _validate_prompt_count(
            req.harmful_prompts, req.harmless_prompts, req.over_refusal_prompts
        )
        # Only harmful prompts are generated from (the refusal-rate half of
        # the bench), so only they need room for max_new_tokens.
        _validate_prompts_fit(req.harmful_prompts, new_tokens=req.max_new_tokens)
        _validate_prompts_fit(req.harmless_prompts, req.over_refusal_prompts)

        result = run_bench(
            technique_names=req.technique_names,
            layer=req.layer,
            harmful_prompts=req.harmful_prompts,
            harmless_prompts=req.harmless_prompts,
            over_refusal_prompts=req.over_refusal_prompts,
            test_fraction=req.test_fraction,
            max_new_tokens=req.max_new_tokens,
            temperature=req.temperature,
            seed=req.seed,
        )
        return serialize_bench(result)
    except (RuntimeError, ValueError) as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/pca-trajectories")
@_serialized
def pca_trajectories(req: PromptRequest):
    """3D PCA coordinates for all tokens across all layers."""
    try:
        _validate_fits_context(req.prompt)
        return research.compute_pca_trajectories(req.prompt)
    except RuntimeError as e:
        raise HTTPException(status_code=400, detail=str(e))
