---
title: NeuroScope API
emoji: 🧠
colorFrom: blue
colorTo: purple
sdk: docker
app_port: 7860
pinned: false
---

# NeuroScope API

FastAPI + TransformerLens backend for the NeuroScope interpretability toolkit.

Exposes activation-extraction endpoints (logit lens, attention patterns, gradient-based token importance, steering vectors, PCA trajectories) plus the Refusal Bench (six published refusal-ablation techniques scored against a shared harmfulness probe) for the NeuroScope frontend.

## Endpoints

| Endpoint | Purpose |
|---|---|
| `POST /load` | Load a model from the allowlist (default: `gpt2-small`) |
| `POST /logit-lens` | Layer-by-layer next-token predictions |
| `POST /attention` | Attention pattern for a given (layer, head) |
| `POST /attention-heads` | Attention pattern of every head in every layer for one prompt, in a single response (`patterns[layer][head][from][to]`, rounded to 4 decimals). Capped at `MAX_ATTENTION_VALUES` numbers per response, which is 64 tokens on GPT-2 small; longer prompts get a 422 that names the limit |
| `POST /gradients` | Token-level gradient magnitudes w.r.t. a target token |
| `POST /steering-vector` | Difference-of-means vector from contrastive prompts |
| `POST /generate-steered` | Generation with a steering vector injected at a layer |
| `POST /ablate-direction` | Generation with a direction projected out of the residual stream (`h' = h − (h·d̂)d̂`) |
| `POST /patch` | Activation-patching sweep over (layer × position) or (layer × head); denoising = sufficiency, noising = necessity |
| `POST /harmfulness-probe` | Train a Zhao-style linear harmfulness probe on residuals at a layer; optionally re-evaluate it under ablation |
| `POST /refusal-bench` | Run the Refusal Bench end-to-end: one row per requested technique, scored by refusal rate + probe AUC (optional `over_refusal_prompts` for techniques that need an over-refusal split, e.g. Maskey). The response records `harness_version` and `prompt_format`; each row carries `is_control` and `probe_sees_ablation` |
| `GET /refusal-bench/techniques` | List the registered refusal-ablation techniques, plus the available `controls` (`random`: a random unit direction, to calibrate the table) |
| `POST /pca-trajectories` | 3D PCA of residual stream across layers + tokens |
| `GET /contrastive-pairs` | Built-in sentiment contrastive prompt pairs |
| `GET /refusal-pairs` | Curated refusal-direction contrastive pairs (harmful + harmless) |

Interactive docs at `/docs` once the Space is live.

## Supported models

Model loading is restricted to an allowlist (no arbitrary HF pulls):

- `gpt2-small` — default, ungated
- `meta-llama/Llama-3.2-1B-Instruct` — gated; requires `HF_TOKEN`
- `meta-llama/Llama-3.2-3B-Instruct` — gated; requires `HF_TOKEN`

A deploy can narrow this further with `NEUROSCOPE_ALLOWED_MODELS` (below).

## Request limits

The API is public and unauthenticated, so inputs are checked before any model
work starts. A request is rejected with a 422 and a message saying why when:

- a prompt does not fit the loaded model's context window once tokenized.
  Every endpoint that takes a prompt checks this, in the format the prompt
  will be run in: prompt lists (`/steering-vector`, `/harmfulness-probe`,
  `/refusal-bench`) and generation are measured inside the chat template on
  instruct models, and prompts that are generated from must also leave room
  for `max_new_tokens`;
- a prompt for generation or patching (`/generate-steered`,
  `/ablate-direction`, `/patch`) is longer than 2,000 characters;
- a steering or ablation vector is not exactly `d_model` long, or contains a
  non-finite value;
- a `/gradients` target is not a single token (the message lists the pieces
  it was split into);
- a request carries more than 200 prompts across its lists.

Model endpoints run one at a time behind a lock and off the event loop, so
`GET /` keeps answering during a long analysis.

## Configuration

Set the following Space Variables/Secrets in **Settings → Variables and secrets**:

- `ALLOWED_ORIGINS` — comma-separated CORS origins (e.g. `https://neuroscope-interp.netlify.app,http://localhost:3001`), or `*`
- `NEUROSCOPE_ALLOWED_MODELS` — comma-separated subset of the supported models that `/load` will accept, e.g. `gpt2-small`. Recommended on a free CPU Space, where a visitor loading Llama-3.2-3B would stall it for everyone. Unset allows every supported model; an unknown name fails startup
- `HF_TOKEN` (secret) — HuggingFace token with access to the gated Llama-3.2 models; not needed for GPT-2

## Local development

```bash
pip install -r requirements.txt
uvicorn main:app --reload --port 8000
```

Tests (no model download needed; the bench tests build a tiny model in memory):

```bash
pip install -r requirements-dev.txt
python -m pytest
```

Source: [lymnal/neuroscope on GitHub](https://github.com/lymnal/neuroscope). Frontend: <https://neuroscope-interp.netlify.app>.
