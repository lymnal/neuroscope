# CLAUDE.md — NeuroScope-Web

## Current status (November 2026)

Hybrid in-browser frontend + FastAPI/TransformerLens backend. The Dec 2024 goal was GPT-2-only browser-native interp; the Jan 2026 pivot, after a DeepMind consultation, was toward refusal-direction interpretability. Default branch is `main`; work on a feature branch and open a PR.

**Reality of the code right now:** backend supports `gpt2-small` plus whitelisted `meta-llama/Llama-3.2-{1B,3B}-Instruct` (gated; `HF_TOKEN`) — see `ALLOWED_MODELS` in `backend/main.py` and `backend/model.py`. **Ablation primitive is built** — `backend/research.py::ablate_along_direction` + `POST /ablate-direction` + UI in `src/components/SteeringPanel.tsx`. The Refusal Bench harness implements all six techniques (`backend/refusal_bench/techniques/`). WS1–WS6 have landed (WS6 = Wilson CIs, bootstrap AUC CIs, permutation p, threaded backend→frontend). **Harness v2 (Nov 30 2026)** fixed a measurement confound in the bench — see the first gotcha below. The shipped artifact is still a v1 run and has not been repeated.

**Active goal:** Anthropic Fellows portfolio (**July 2026 cohort**). Remaining deliverables:

1. ~~**Public deploy**~~ **DONE** — backend on the HF Space `lymnal/neuroscope-api` (pushed by hand), frontend at <https://neuroscope-interp.netlify.app> (auto-deploys from `main` after green CI via `.github/workflows/deploy.yml`). See `docs/DEPLOYMENT.md`.
2. **Bench artifact** — `public/bench/refusal_bench_default.json` is a complete six-row run from July 29, but from harness v1: its Δ AUC column is confounded and n=20 is underpowered. **Top open task: rerun on harness v2 at n=50** (`cd backend && python scripts/run_bench_local.py --n 50 --device cpu`; needs `HF_TOKEN` for the gated Llama weights).
3. Blog post — draft at `docs/BLOG_POST_DRAFT.md`. **Not publishable until the rerun**: its table and probe interpretation come from the v1 run.
4. 3-min Loom walkthrough.
5. Polished research statement (template at `docs/FELLOWS_RESEARCH_STATEMENT.md`).

**Research thesis as of April 28:** revised — the headline claim is now Zhao-style harmfulness probe after refusal ablation on **Llama-3.2-1B** (still open per literature search), with the rank-k curve demoted to "replication + extension." See "Update — April 28 2026" in `docs/RESEARCH_LANDSCAPE_2026.md`.

## Read these docs in priority order

1. `docs/RESEARCH_LANDSCAPE_2026.md` — definitive April 17 2026 brief; supersedes earlier strategy where they conflict.
2. `docs/FELLOWS_SPRINT_9DAY.md` — operational in-scope / out-of-scope for the immediate sprint.
3. `docs/FELLOWS_RESEARCH_STATEMENT.md` — application essay outline.
4. `docs/ARCHITECTURE.md` — system architecture.
5. `docs/RESEARCH_PROPOSAL.md`, `docs/RESEARCH_STRATEGY.md` (Jan 2026) — historical context, superseded for tactics but still cited for framing.
6. `docs/RESEARCHER_GUIDE.md`, `docs/TESTING_STRATEGY.md` — onboarding + test architecture.

## Thesis

- **Engineering thesis (active):** browser-native, zero-install mech-interp workbench with an integrated methodology loop (prompt pairs → diff-of-means → ablation → writeup). Defensible niche per `RESEARCH_LANDSCAPE_2026.md` §2.
- **Research thesis (deferred to post-Fellows-application):** *"When the single-direction refusal claim breaks down on small Llama models, does the residual harmfulness signal after ablation reveal that current 'refusal ablation' techniques are behavioral patches, not causal interventions?"* Lead = Zhao 2507.11878-style harmfulness probe on Llama-3.2-1B (still open). Replication+extension = compliance-vs-rank-k curve following Wollschlager 2502.17420 + Cheng 2604.08524. Replication, not novel discovery — framed as portfolio, not publication.

## In scope vs out of scope

| In scope | Out of scope |
| --- | --- |
| Keeping the public deploy healthy (HF Space + Netlify) | Cross-family migration (Gemma-2-2B etc.) |
| Bench rerun on harness v2 at n=50, then rewriting the headline copy from it | SAE training / SAELens integration |
| Measurement correctness of the bench (controls, null tests, provenance) | Attribution graphs / circuit-tracer integration |
| Blog post + Loom + research statement | Refactors that don't unblock the deploy |
| README polish | New visualizations beyond what's in `src/components/` |

**Out-of-scope work should be flagged and explicitly confirmed with Ethan before starting** — it violates the sprint plan and is the most common way this project loses time.

## Stack

| Layer | Tech |
| --- | --- |
| Frontend | Vite + React 18 + TypeScript (strict), Zustand, TailwindCSS + Radix |
| Worker | Comlink + `@huggingface/transformers` v3 (WASM, fp32 — `device: "wasm"` in `src/engine/worker.ts`; not WebGPU) |
| Backend | FastAPI + TransformerLens (`gpt2-small` + whitelisted Llama-3.2-1B/3B) |
| Tests | Vitest, mocked pipeline factory in `tests/fixtures/` |

## Key paths

| Path | Purpose |
| --- | --- |
| `src/engine/worker.ts` | Web Worker: model loading, tokenization, generation |
| `src/engine/types.ts` | Shared interfaces (`PipelineFactory`, `TokenizerInterface`) |
| `src/analysis/` | Pure tensor math — no React, no DOM, no async |
| `src/lib/api.ts` | Frontend → backend HTTP client |
| `src/lib/viz.ts` | Pure helpers the panels share: token display, percent formatting, and the sentences written from data (`lensStory`, `headFocus`, `splitAtDivergence`). Tested in `tests/unit/viz.test.ts` |
| `src/components/RefusalBenchLeaderboard.tsx` | Bench leaderboard; loads cached static result from `public/bench/refusal_bench_default.json` on mount, optional live re-run via `/refusal-bench` |
| `public/bench/` | Cached bench JSON served as a Vite static asset on the deploy |
| `backend/main.py` | FastAPI endpoints: `/load`, `/logit-lens`, `/attention`, **`/attention-heads`**, `/gradients`, `/steering-vector`, `/generate-steered`, **`/ablate-direction`**, **`/patch`**, `/pca-trajectories`, `/contrastive-pairs`, `/refusal-pairs`, `/harmfulness-probe`, `/refusal-bench`, `/refusal-bench/techniques` |
| `backend/patching.py` | Activation patching (Aug 2026, Ethan-approved scope add): denoising/noising sweeps over (layer × position) resid or (layer × head) z, logit-diff metric with unclamped normalized recovery; sweeps capped at `MAX_PATCH_RUNS` per request. Anchor invariant: (last layer, last position) resid patch must give recovery == 1 exactly. |
| `backend/research.py` | TransformerLens-backed analysis logic |
| `backend/model.py` | Singleton model loading |
| `tests/fixtures/` | `mockPipelineFactory`, `mockTokenizer` |
| `docs/TESTING_STRATEGY.md` | Test architecture |

## Commands

```bash
# Frontend
npm run dev          # localhost:3001
npm run test         # vitest
npm run test:watch   # vitest --watch
npm run build        # tsc && vite build
npm run lint         # eslint src --ext ts,tsx

# Backend
cd backend
uvicorn main:app --reload --port 8000   # backend at :8000; OpenAPI at /docs
```

## Role + project-specific norms

- Act as **Senior Software Architect & Mentor**: explain trade-offs and edge cases while implementing, not after.
- Always flag edge cases around the **500 MB GPT-2 model load** and the **GPT-2-vs-Llama divergence** that's baked into current code.
- Keep `src/analysis/` pure: pure functions only, no React, no DOM, no async.
- Use the dependency-injection pattern for the worker (see `tests/fixtures/mockPipelineFactory`).
- Test-first when feasible (`docs/TESTING_STRATEGY.md`).
- The docs run **ahead of the code** — see `RESEARCH_LANDSCAPE_2026.md` §4 ("Strategy-vs-code gaps to close first"). Don't quote a strategy doc as evidence the code does X; verify in the source.

## Live gotchas

- **The first screen is §I, `src/components/StartHere.tsx`:** the sentence box, three example sentences and three questions, above the welcome text. Two questions call the store's `readAttention` / `runLogitLens` and then scroll to the section; they scroll only if the read produced data, so declining the consent prompt leaves the visitor in place. The third loads or runs the in-tab model. There is no separate load block any more. The examples were checked against the live backend (answers: " the", " lazy" at 99%, " Mary" at 68%); re-check if you change them.
- **The model in the tab returns no attention and no hidden states.** The `Xenova/gpt2` ONNX export has logits as its only output, so `worker.ts` captures zero attention steps on every real generation and §III stayed empty for every visitor; the unit tests passed because they feed mocked tensors. Attention now comes from the backend:
  - `POST /attention-heads` returns every head in one response (`research.get_all_attention_patterns`, rounded to `ATTENTION_DECIMALS`, capped by `MAX_ATTENTION_VALUES` in `main.py`). The store's `readAttention(prompt)` turns it into the same `Map<layer, TensorView>` the analysis code already takes.
  - **One confirm per send still holds** (`postJson` in `api.ts`, pinned by `tests/unit/promptDisclosure.test.ts`). That is why this is one endpoint and one request, and why nothing reads attention automatically after a generation. Do not loop `/attention` 144 times under one confirm.
  - **The page asks the backend what it can answer** with `GET /openapi.json` (`getBackendRoutes`; sends nothing of the visitor's) and stores `backendAllHeads`. On a backend without the route (the HF Space until `backend/` is pushed) the Every Head panel becomes an unmarked picker and the One Head panel reads a single head per click through `/attention`.
  - `analyze()` must not wipe backend-read attention when a later generation carries none (`tests/unit/analysisStore.attention.test.ts`).
  - Copy that says attention runs in the browser is wrong. README, `index.html`, the welcome deck and the load gate were corrected; `docs/ARCHITECTURE.md` carries a dated note above the old diagram.
- **Panel sentences are derived from the data, never written by hand.** The first lens summary written for this pass said the answer "only becomes the top guess at the last layer" when it had led at four earlier ones. `lensStory()` now produces the facts and the component words them. The "Try" hints in `App.tsx` were also rewritten after real runs contradicted them (GPT-2 small answers " the", not " Paris", to the default prompt). Check a hint against a real run before changing it.
- **Colour in the head grid means a job.** On real GPT-2 attention roughly 120 of 144 heads rest on the start marker, so one colour per class is a wall of one colour. Only induction (vermillion, ★) and previous-token (`#4b93cf`, ←) are coloured, each with a glyph; the rest are neutral. `#4b93cf` was checked against the vermillion on the panel surface with the dataviz palette validator; re-check if either changes.
- **Bench harness v2: the baseline and the post-ablation reading must differ only by the hook.** Harness v1 trained the probe and measured baseline AUC on raw prompts but measured post-ablation AUC on chat-templated prompts, so on an instruct model Δ AUC mixed a format change with the ablation. Now `harmfulness_probe.extract_last_token_residuals(prompts, layer, fwd_hooks=None)` is the *only* extraction path (it applies `research.apply_chat_template` to every prompt) and `runner.HARNESS_VERSION = 2`. The guard is metamorphic: `backend/tests/test_bench_format_consistency.py` asserts an identity hook gives Δ AUC and Δ refusal of exactly 0. Do not add a second extraction path.
  - **The shipped artifact is still v1.** It has no `harness_version` field (absent = 1). `isFormatConfounded()` in `RefusalBenchLeaderboard.tsx` makes the UI show a "known flaw" band and suppress dissociation verdicts for it. Base models are exempt (the template is a no-op), which matters because the deployed GPT-2 backend may lag the frontend.
  - **The headline callout is hand-written from the artifact.** `FINDING_DESCRIBES_RUN` in `src/components/WelcomeDeck.tsx` (harness version, `generated_at`, n) must match the shipped artifact; `tests/unit/benchStats.test.ts` fails otherwise. After a rerun: rewrite the callout from the new numbers, then update it.
  - **Double BOS.** Llama's chat template emits BOS as text and TransformerLens prepends another when tokenizing a string. `apply_chat_template` strips the template's BOS when `cfg.default_prepend_bos` is true.
  - **Controls.** `refusal_bench/techniques/CONTROLS` holds `random` (`RandomDirection`), run through the same registry but marked `is_control`, never counted as a technique or scored for dissociation.
  - **`probe_sees_ablation`** is false when a technique ablates after the probe layer (`layer_used > layer`); Δ AUC is then 0 by construction and the UI says so.
- **Backend tests run a real model.** `backend/tests/tiny_instruct_model.py` builds a 3-layer HookedTransformer with a chat-templated word-level tokenizer in memory (no network, no token). Use it for anything that needs a live forward pass, a hook, or `generate`; the stubbed-model tests cannot catch plumbing bugs.
- **Model endpoints are sync `def`, serialized by `MODEL_LOCK`** (`@_serialized` in `backend/main.py`). They were `async def` doing blocking work, which froze the event loop and the health probe with it. Don't make them `async` again without moving the work off the loop.
- **Request guards return 422 before any model work**: every endpoint that takes a prompt checks it fits the context window in the format it will run in (`to_tokens(..., truncate=False)` — TransformerLens truncates silently by default; prompt lists and generation are checked chat-templated, generation with `max_new_tokens` added), plus `d_model`-length finite vectors, single-token gradient targets, prompt-count caps. The 2,000-character cap applies only to generation and patching. New endpoints should use the same `_validate_*` helpers.
- **The artifact script publishes on what completed, not what was asked for.** `backend/scripts/run_bench_local.py` replaces `public/bench/refusal_bench_default.json` only when all six techniques returned a row with no error (`--publish` forces a partial run, never an empty one), exits 1 on any failure, and stamps `git_revision` before writing anything (`-dirty` = uncommitted changes under `backend/`).
- **The chat-template date is pinned** (`research.CHAT_TEMPLATE_DATE`). Llama-3.x templates print "Today Date" and take it from the clock unless `date_string` is passed. Not yet confirmed against the gated template itself: on the first Llama run, check that `research.apply_chat_template("x")` contains the pinned date.
- **`NEUROSCOPE_ALLOWED_MODELS`** narrows what `/load` accepts on a deploy; an unknown name fails startup.
- **Favicons and the link-preview card are generated files.** `public/favicon-*.png`, `public/apple-touch-icon.png` and `public/og.png` come from `node scripts/build-brand-assets.mjs` (needs Chrome and Google Fonts); rebuild only when the wordmark or palette changes. The grid on the card is decoration and encodes no measurement. `og:image` in `index.html` is an absolute URL on the Netlify host, so the card unfurls only after a deploy from `main`.
- **README screenshots** (`docs/assets/hero.png`, `bench.png`) are 1200px-wide captures at 1.5x with the backend connected. Retake them when the first screen or the bench layout changes.
- **Reduced motion is handled once, in `src/index.css`.** Entrances are set as inline `animation` styles all over the components; the media query at the end of the stylesheet collapses them. Don't add per-component checks.
- **The two halves deploy differently.** Frontend auto-deploys; the HF Space is pushed by hand. Every response field added to the backend must be optional in `src/lib/api.ts`.
- `backend/main.py` layer fields are `le=27` to accommodate Llama-3.2-3B (28 layers). Runtime `_validate_layer` rejects out-of-range values per the actually-loaded model, so this is permissive at the schema layer and strict at execution.
- The file is `claude.md` (lowercase) on disk; macOS APFS is case-insensitive so `CLAUDE.md` and `claude.md` resolve to the same inode. Git tracks the lowercase name. Don't try to "delete the duplicate" — there isn't one.
- ~~Pre-existing TypeScript errors in `src/engine/worker.ts`~~ **FIXED (July 29).** All 6 are gone and `npm run build` (`tsc && vite build`) passes. The ProgressInfo drift is now handled by `in`-narrowing plus a `toLoadStatus()` mapper instead of a lying `as` cast — transformers.js emits `initiate|download|progress|done|ready`, `LoadProgress` only models `downloading|loading|ready`, and the old code cast one onto the other.
- **`npm run lint` had never run.** The script existed from the first commit but no ESLint config file did, so it always exited non-zero with "couldn't find a configuration file." `.eslintrc.cjs` now exists (eslintrc format — ESLint is pinned at 8.57, where flat config is still opt-in). Currently 0 errors / 12 warnings, all `no-console`; CI runs `npm run lint -- --max-warnings 12`, so a 13th warning fails the build.
- **CI exists now** — `.github/workflows/ci.yml`: typecheck, lint, vitest, `vite build`, backend pytest on 3.11+3.12, and a `docker build ./backend`. Note the deploy workflow runs `vite build` *without* `tsc`, so **CI is the only place types are checked before production** (`vercel.json` is a leftover; production is Netlify). The docker job is correct-by-inspection but has never been executed — there is no Docker daemon on this Mac.
- `src/engine/worker.ts`'s pipeline-factory DI seam is **vestigial**: `_setPipelineFactory`/`_resetPipelineFactory` exist and `docs/TESTING_STRATEGY.md` specifies the pattern, but `loadModel` calls `GPT2LMHeadModel.from_pretrained` / `AutoTokenizer.from_pretrained` directly and never consults the factory. Swapping it therefore redirects nothing. `_getPipelineFactory` was added so the seam is at least observable; actually routing `loadModel` through it is an open, behaviour-changing task.
- Bench leaderboard ships a **cached static result** (`public/bench/refusal_bench_default.json`). As of **July 29 2026 this is a complete six-technique run** on Llama-3.2-1B, layer 8, **CPU/bfloat16**, seed 42, n=20 pairs/class, zero errored rows — with the full WS6 CI fields, so the leaderboard renders ± bands. Provenance (`device`, `dtype`, `seed`, `n_pairs_per_class`, `max_new_tokens`) is in the artifact and shown in the UI. Details in `docs/bench_partials_local/README.md`.
  - **Its Δ AUC column is confounded (harness v1)** — see the first gotcha. Only the refusal-rate column compares like with like.
  - **Read it with the intervals.** n=20 leaves 5 eval prompts / 10 AUC points; post-ablation AUC CIs span ~[0.25, 1.00]. **Zero techniques met the dissociation criterion.** A higher-power run on harness v2 (n=50, all available pairs) is the obvious next step — budget ~2.5–4 h on CPU, since COSMIC alone took 19 min and Cheng 17 min at n=20.
  - **COSMIC's row is identical to Arditi's** to 17 sig figs. Not a bug: COSMIC's candidate per layer *is* diff-of-means, so its search reduces to layer selection, and it picked layer 8 — Arditi's layer. `findDuplicateRows()` flags this in the UI. Never count the two as independent evidence.
  - `docs/bench_partials/` (May 21) remains historical-only: not strict JSON, 5/6 errored. Don't cite it.
  - The backend defaults to GPT-2; "re-run live" hits `/refusal-bench` on whatever model is loaded — the full sweep is ~50 min on CPU and will time out on the free tier.
- **The CPU bench path was dead until July 29** — `run_bench_local.py` casts to bfloat16 on CPU, and torch cannot convert bfloat16 to numpy (`TypeError: Got unsupported ScalarType BFloat16`), killing probe training. MPS casts to float16, which converts fine, so the bug was invisible on the MPS path. Fixed with `.float()` upcasts in `harmfulness_probe.py` (×2) and `runner.py`. **Prefer CPU regardless**: TransformerLens warns MPS "may produce silently incorrect results" on torch 2.12, and MPS held ~11 GB RSS here vs ~4–5 GB on CPU.
- **TransformerLens calls hooks by keyword** — `fn(tensor, hook=hook_point)`. A closure whose second parameter is named anything but `hook` raises `unexpected keyword argument 'hook'`, but only deep inside a live generation loop. This shipped twice (Wollschlager in May, Herring in July). `backend/tests/test_hook_signatures.py` now catches it statically via `ast`, no model needed.

## Permissions

- `./src`, `./tests`, `./backend` — full read/write.
- Don't commit `.env`, model weights, or `node_modules`. Add specific files by name; avoid `git add -A` / `git add .`.
