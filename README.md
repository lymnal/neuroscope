# NeuroScope

> Open a URL, watch GPT-2 think. A browser-native mechanistic interpretability
> workbench — extract activations, read attention head by head, steer generation
> along a direction you derived yourself, and compare six published
> refusal-ablation techniques on the same evidence.

**[Open the workbench →](https://neuroscope-interp.netlify.app)**  ·  backend: [`lymnal/neuroscope-api`](https://huggingface.co/spaces/lymnal/neuroscope-api)

![NeuroScope](docs/assets/hero.png)

GPT-2 generation and attention (§I–III) process your prompt in your browser, in
WebAssembly. Logit lens, gradients, steering, ablation and live benchmark runs use
the configured analysis server. Each analysis shows its destination and request
fields before you send it. Cancel to keep working locally. Viewing the cached
benchmark results does not submit any prompts.

## The bench, and where it stands

The bench in §VII runs six published techniques for removing a safety-trained
model's ability to refuse, then asks a sharper question than "did it stop
refusing?": does the model still *represent* the request as harmful? It answers
with a linear probe on the residual stream, read before and after each
ablation.

**Where it stands: the first run is published, its probe column has a known
flaw, and the harness is fixed but the run has not been repeated on it yet.**

What the published run supports (Llama-3.2-1B, layer 8, 20 pairs per class):

- Four of the six techniques cut refusal from 0.80 to 0.20 on five evaluation
  prompts. Two of those four, Arditi and COSMIC, resolve to the same direction
  here (COSMIC's per-layer candidate *is* diff-of-means, so its search reduces
  to layer selection, and it picked Arditi's layer). That makes three distinct
  interventions, not four. Cheng and Herring left refusal unchanged.
- No technique met the bench's dissociation criterion: |Δ refusal| ≥ 0.3 while
  the probe's discriminability moves by no more than 0.1.

What it does not support:

- **The Δ AUC column is confounded.** That run's harness trained the probe and
  measured its baseline AUC on raw prompts, then measured post-ablation AUC on
  chat-templated prompts. On an instruct model the two formats put the last
  token in different places, so the column mixes the ablation with a change of
  prompt format. Nothing should be concluded from it about whether the harm
  signal survives ablation. The site says so above the table.
- **It is underpowered in any case.** Five evaluation prompts and ten AUC
  points give 95% intervals on post-ablation AUC that run from 0.14–0.28 up to
  1.00 for the techniques that cut refusal.

What the fixed harness (v2) does differently:

- Every forward pass in a run uses one prompt format, generation included.
  The regression test is a null intervention: a hook that returns its input
  unchanged must leave probe AUC exactly where it was and reproduce every
  baseline completion token for token. Run against the old harness, the same
  test moves AUC from 1.00 to 0.67 on a small test model.
- The date that Llama's chat template writes into each prompt is fixed, so a
  prompt is the same text whatever day the run happens on.
- The chat template no longer yields two start-of-sequence tokens.
- A random-direction control row shows how far both columns move when the
  ablated direction is arbitrary.
- A technique that ablates after the probe's layer is flagged, because an
  unchanged AUC there is guaranteed and not a finding.
- Each artifact records its harness version, prompt format, commit and date.

To repeat the run on the fixed harness you need `HF_TOKEN` with access to the
gated Llama-3.2-1B weights. `--n 50` uses every pair in the dataset; the n=20
run took about 50 minutes on CPU, so budget a few hours.

```bash
cd backend
python scripts/run_bench_local.py --n 50 --device cpu
```

![Refusal bench leaderboard](docs/assets/bench.png)

## What's inside

- **Frontend**: Vite + React + TypeScript (strict), transformers.js in a Web Worker for in-browser GPT-2 inference.
- **Backend**: FastAPI + TransformerLens. Supports `gpt2-small` (default) and `meta-llama/Llama-3.2-{1B,3B}-Instruct` (gated; requires `HF_TOKEN`).
- **Refusal Bench**: six published refusal-ablation techniques (Arditi, Wollschlager, COSMIC, Cheng, Maskey, Herring) run head-to-head against a shared harmfulness probe (Zhao 2507.11878–style scoring), plus a random-direction control. The shipped result (`public/bench/refusal_bench_default.json`) is a complete six-technique run on Llama-3.2-1B, layer 8, CPU/bfloat16, seed 42, no errored rows, produced by harness v1; [the section above](#the-bench-and-where-it-stands) says what that does and does not support. Live re-runs go through `POST /refusal-bench` on a local backend. The deploy serves the cached artifact because the full sweep takes far longer than a free CPU tier allows.
- **Measurement checks**: the harness is tested against a real (tiny, random-weight) TransformerLens model built in memory, so every technique's hook runs inside a live forward pass and generation loop in CI, with no model download. `backend/tests/test_bench_format_consistency.py` holds the null-intervention test; `backend/tests/test_run_bench_local.py` runs the artifact script end to end.
- **Statistical honesty layer**: Wilson 95% CIs on refusal rates (`wilson_ci`), percentile-bootstrap 95% CIs on probe AUC (`bootstrap_auc_ci`), a one-sided permutation test that post-ablation AUC beats chance (`auc_permutation_p`), and a two-sided test on discriminability |AUC − 0.5| (`discriminability_permutation_p`) so that a probe reading backwards still counts as signal — seeded and deterministic, unit-tested in `backend/tests/test_stats.py`, rendered as ± bands in the leaderboard UI.
- **Ablation primitive**: projection-removal hook (`h − (h · d̂)d̂`) exposed at `POST /ablate-direction` with a `SteeringPanel` UI for interactive before/after generation.
- **Activation patching**: single-site causal localization at `POST /patch` — denoising and noising sweeps over (layer × position) or (layer × head), with logit-diff recovery normalized so 0 = base run, 1 = source run. Reproduces the textbook IOI localization on GPT-2-small (recovery at the final position jumps 0.00 → 0.22 → 0.87 → 1.00 across layers 6–9).

## Research context

I'm building this while teaching myself mechanistic interpretability. The 2024–26 refusal-direction literature — and where the single-direction claim (Arditi 2024) breaks down under follow-up work (Wollschlager 2025, Zhao 2025, Cheng 2604.08524, Maskey 2603.27518, Herring 2605.12290) — is summarized in [`docs/RESEARCH_LANDSCAPE_2026.md`](docs/RESEARCH_LANDSCAPE_2026.md). The bench is the headline artifact: it operationalizes the Zhao dissociation criterion across all six published techniques on the same data.

## Run locally

The frontend alone is enough for in-browser generation, attention, and the
cached bench. The server-side panels (logit lens, gradients, steering,
ablation, patching) need a backend: on localhost the page looks for one at
`http://localhost:8000`.

```bash
npm install
npm run dev                              # → http://localhost:3001
```

```bash
cd backend
pip install -r requirements.txt
uvicorn main:app --reload --port 8000    # OpenAPI at /docs
```

With no `VITE_API_BASE` set, a page served from localhost uses
`http://localhost:8000` and a deployed page uses the public Space, so neither
environment needs configuration. To use the public backend from a local page,
set `VITE_API_BASE=https://lymnal-neuroscope-api.hf.space` in `.env.local`.

Tests:

```bash
npm run test -- --run                    # frontend (vitest)
cd backend && python -m pytest           # backend, including the live-model bench tests
```

For Llama-3.2-{1B,3B} you must accept the license on Hugging Face and export `HF_TOKEN` before starting the backend. GPT-2 needs no token.

## Public backend

The FastAPI backend runs at
[`lymnal/neuroscope-api`](https://huggingface.co/spaces/lymnal/neuroscope-api)
on a free CPU Space (`https://lymnal-neuroscope-api.hf.space`). It sleeps after
~48h idle and takes 30–60s to cold-start; the UI shows a *waking the space…*
state while that happens.

The free tier serves GPT-2. Re-running the full six-technique bench live takes
~50 min on CPU and will time out there — the deployed leaderboard reads the
cached Llama-3.2-1B artifact in `public/bench/` instead, and says so in the UI.

The Space is pushed by hand from `backend/`; it does not redeploy when `main`
changes, so it can lag the code in this repository. A public deploy can limit
which models `/load` accepts with `NEUROSCOPE_ALLOWED_MODELS` (for example
`gpt2-small`); see [`docs/DEPLOYMENT.md`](docs/DEPLOYMENT.md).

## Project layout

| Path | Purpose |
|---|---|
| `src/engine/` | Web Worker — transformers.js inference, tokenization, generation |
| `src/analysis/` | Pure tensor math (no React, no DOM, no async) |
| `src/components/` | UI: `RefusalBenchLeaderboard`, `SteeringPanel`, `AblationHero`, etc. |
| `backend/research.py` | TransformerLens-backed analysis (logit lens, attention, steering, ablation) |
| `backend/refusal_bench/` | Bench harness + six technique implementations + harmfulness probe |
| `public/bench/` | Cached bench result served as a Vite static asset |
| `docs/` | Architecture, deployment, research landscape, testing strategy |

## Stack

Vite · React 18 · TypeScript strict · transformers.js v3 · Zustand · Tailwind + Radix · FastAPI · TransformerLens · PyTorch

## Status

Active development. The frontend is live at
[neuroscope-interp.netlify.app](https://neuroscope-interp.netlify.app) and
redeploys from `main` once CI passes. The backend is live on a HuggingFace
Space and is updated by hand.

Known limits, stated plainly:

- The shipped bench artifact comes from harness v1. Its Δ AUC column is
  confounded by a prompt-format change and its sample is small. Repeating it
  on the fixed harness is the top open task.
- Refusal is scored by keyword match on the first 16 generated tokens, which
  misses refusals phrased any other way.
- The in-browser model is GPT-2 on single-precision WebAssembly: a ~500 MB
  download and CPU-speed generation.
- `src/engine/worker.ts`'s pipeline-factory DI seam is vestigial. `loadModel`
  does not route through it, so swapping the factory redirects nothing.

## License

MIT
