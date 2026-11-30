# Deployment Guide

> NeuroScope is live: frontend on **Netlify**, backend on a free
> **HuggingFace Space**. This guide records how each half is deployed and how
> to rebuild either from scratch.

| Half | URL | How it updates |
|---|---|---|
| Frontend | <https://neuroscope-interp.netlify.app> | Automatically. `.github/workflows/deploy.yml` builds and uploads to Netlify after CI passes on a push to `main`. |
| Backend | <https://lymnal-neuroscope-api.hf.space> (Space `lymnal/neuroscope-api`, Docker SDK, `cpu-basic`) | **By hand.** Push the contents of `backend/` to the Space's git repo (§1b). Nothing redeploys it when `main` changes. |

Because the two halves update differently, the deployed frontend is often newer
than the deployed backend. Frontend code must keep working against an older
backend: treat every response field added after the last Space push as
optional.

| Thing | State | Where |
|---|---|---|
| Backend Dockerfile | ✅ committed | `backend/Dockerfile` (+ `.dockerignore`) |
| Pinned requirements | ✅ committed | `backend/requirements.txt` |
| Configurable CORS | ✅ committed | `backend/main.py` — `ALLOWED_ORIGINS` env |
| Model allowlist | ✅ committed | `backend/main.py` — `SUPPORTED_MODELS`, narrowed per deploy with `NEUROSCOPE_ALLOWED_MODELS` |
| Frontend API base URL | ✅ committed | `src/lib/api.ts` — `VITE_API_BASE`, with a public-Space fallback off localhost |
| Netlify config | ✅ committed | `netlify.toml` (COOP/COEP headers, SPA redirect) |
| Deploy workflow | ✅ committed | `.github/workflows/deploy.yml` |
| HF Space | ✅ live | `lymnal/neuroscope-api` |
| `ALLOWED_ORIGINS` on the Space | ✅ set to `*` | see §1f |
| Netlify site | ✅ live | `neuroscope-interp.netlify.app` |
| Loom walkthrough | ❌ not done | Ethan |

`vercel.json` is left over from the original plan (Vercel) and is not used by
the production deploy.

### §1f — CORS on the live Space

`ALLOWED_ORIGINS` is set to `*`. The API is public, unauthenticated, sets no
cookies, and runs with `allow_credentials=False`, so a browser-origin allowlist
is not the abuse boundary — anything that would abuse the free CPU can do it
with a direct request, which CORS never sees. The upside is that any frontend
origin (preview deploys included) works without re-configuring the Space.

To tighten it to a specific frontend later:

```bash
curl -X POST -H "Authorization: Bearer $HF_TOKEN" -H "Content-Type: application/json" \
  -d '{"key":"ALLOWED_ORIGINS","value":"https://neuroscope-interp.netlify.app,http://localhost:3001"}' \
  https://huggingface.co/api/spaces/lymnal/neuroscope-api/variables
```

Setting a variable restarts the Space. That drops the loaded model, which is
harmless — the frontend loads one on connect (see `checkBackend` in
`src/store/analysisStore.ts`).

---

## 0. Prerequisites

- A HuggingFace account, and **license acceptance on
  [meta-llama/Llama-3.2-1B-Instruct](https://huggingface.co/meta-llama/Llama-3.2-1B-Instruct)**
  if you want the Space to serve Llama at all. GPT-2 needs nothing.
- An HF access token with `read` scope (Settings → Access Tokens).
- A Netlify account, and a personal access token for it stored as a GitHub
  Actions secret (§2).

---

## 1. Backend → HuggingFace Spaces (Docker SDK)

### 1a. Create the Space

1. https://huggingface.co/new-space
2. **SDK: Docker** (blank template). **Hardware:** CPU basic (free). **Public.**
3. Name it `neuroscope-api`. The resulting URL is
   `https://<user>-neuroscope-api.hf.space` — note the **dash**, not a slash;
   this is the value `VITE_API_BASE` needs later.

### 1b. Push the backend

The Space is a git repo whose **root** must be what the Dockerfile sees. Our
Dockerfile lives in `backend/` and does `COPY . .`, so push the *contents* of
`backend/`, not the whole monorepo:

```bash
git clone https://huggingface.co/spaces/<user>/neuroscope-api /tmp/neuroscope-space
rsync -a --delete \
  --exclude '.git' --exclude '.venv' --exclude '__pycache__' \
  --exclude '.pytest_cache' --exclude 'tests' \
  backend/ /tmp/neuroscope-space/
cd /tmp/neuroscope-space && git add -A && git commit -m "deploy: NeuroScope API" && git push
```

`backend/README.md` already carries the YAML front-matter (`title`, `sdk: docker`,
`app_port`) that the Space card needs — that is why it must be copied too.

> **Do not hand-write a new Dockerfile or requirements.txt.** The pinned set in
> `backend/requirements.txt` includes two constraints that are easy to lose and
> break the build: `transformers>=4.37.2,<5.0` (transformer-lens 2.11 imports
> `transformers.TRANSFORMERS_CACHE`, removed in 5.x) and `huggingface-hub<1.0`.
> An abbreviated requirements list — like the one the old version of this guide
> printed — omits both and the Space fails at import time.

### 1c. Set Variables and secrets

Space → **Settings → Variables and secrets**:

| Key | Kind | Value |
|---|---|---|
| `ALLOWED_ORIGINS` | Variable | `*`, or `https://<your-frontend-url>,http://localhost:3001` |
| `NEUROSCOPE_ALLOWED_MODELS` | Variable | `gpt2-small` — recommended on a free CPU Space (see §1e) |
| `HF_TOKEN` | **Secret** | your HF read token — only needed for the gated Llama models |

### 1d. Verify

```bash
curl https://<user>-neuroscope-api.hf.space/
```

Expect `{"status":"ok","service":"neuroscope-api"}`. Then smoke-test a load:

```bash
curl -X POST https://<user>-neuroscope-api.hf.space/load \
  -H 'Content-Type: application/json' -d '{"model_name":"gpt2-small"}'
```

First call is 20–40s (download + load). Interactive docs at `/docs`.

### 1e. Known pitfalls

- **Only allowlisted models load.** `SUPPORTED_MODELS` in `main.py` is
  `gpt2-small` + the two Llama-3.2 Instruct sizes; anything else is rejected
  with a 422.
- **Narrow the allowlist on a public deploy.** The API is unauthenticated, so
  without a restriction any visitor can ask `/load` for Llama-3.2-3B and take
  the Space down for everyone else while it downloads and loads. Set
  `NEUROSCOPE_ALLOWED_MODELS=gpt2-small` (comma-separated for more). An
  unknown name fails startup on purpose, so a typo cannot silently disable the
  restriction. Unset, every supported model is allowed, which is the right
  default for local work.
- **One analysis runs at a time.** Model endpoints are serialized behind a
  lock and run off the event loop, so the health check at `GET /` still answers
  while a long analysis is in progress. A second analysis waits its turn.
- **Llama on free CPU is a trap.** Llama-3.2-1B loads in ~16 GB but generation
  is minutes per prompt. The demo path is GPT-2; Llama numbers come from the
  cached bench artifact, not from live Space traffic.
- **`/refusal-bench` will time out on the free tier.** This is why
  `backend/scripts/run_bench_local.py` exists and why the leaderboard ships a
  cached JSON. Do not advertise live re-runs on the deploy.
- **Free Spaces sleep after ~48h idle**; the first request after that takes
  30–60s while the container starts.
- **The model cache is inside the container** (`/app/.cache/huggingface`), so it
  re-downloads on every cold start. Fine for a portfolio demo.
- **`TRANSFORMERS_CACHE` is deprecated** in transformers 4.x in favour of
  `HF_HOME`. The Dockerfile sets both; expect a deprecation warning in the log.
  It is noise, not a failure.

---

## 2. Frontend → Netlify (GitHub Actions)

Production deploys are done by `.github/workflows/deploy.yml`, not by Netlify's
own git integration. It runs when the CI workflow finishes successfully for a
push to `main` (and can be started by hand from the Actions tab), so a commit
that fails typecheck, lint, tests or the backend image build never ships.

What the workflow does:

1. Checks out exactly the commit CI approved.
2. `npx vite build` with `VITE_API_BASE=https://lymnal-neuroscope-api.hf.space`.
3. Copies `netlify.toml` into `dist/` and zips it. A direct upload reads its
   configuration from the uploaded files, so without this step the COOP/COEP
   headers are lost and transformers.js falls back to its single-threaded
   runtime.
4. Uploads the zip to Netlify's deploy API and waits for the deploy to be ready.
5. Fetches the live page and fails unless it returns 200 with both isolation
   headers.

### 2a. Rebuilding it from scratch

1. Create a Netlify site (any name; the current one is `neuroscope-interp`).
2. In the GitHub repo, add two Actions secrets to the `production`
   environment: `NETLIFY_AUTH_TOKEN` (a Netlify personal access token) and
   `NETLIFY_SITE_ID` (the site's API ID).
3. If the site name changed, update the URL in `deploy.yml` (environment URL
   and the verification step) and in the README.
4. Push to `main`, or run the Deploy workflow by hand.

> **Typecheck lives in CI only.** The deploy runs `vite build`, not
> `npm run build` (`tsc && vite build`). Types are checked by
> `.github/workflows/ci.yml`, and the deploy only runs after CI passes. If you
> remove the typecheck step there, nothing checks types before production.

### 2b. Confirm the bench artifact shipped

The leaderboard fetches `/bench/refusal_bench_default.json` as a static asset.
Anything in `public/` is copied verbatim into `dist/`, so:

```bash
curl -sI https://neuroscope-interp.netlify.app/bench/refusal_bench_default.json | head -1
```

A 404 here means the leaderboard renders empty on the live site while working
locally.

### 2c. CORS

`ALLOWED_ORIGINS` on the Space is `*` (§1f), so a new frontend origin needs no
backend change. If you tighten it, add the frontend's production URL.

---

## 3. End-to-end check

In a clean/incognito browser:

1. Visit the frontend URL — page paints, no console errors.
2. The Refusal Bench leaderboard shows rows from the cached artifact.
3. "Load model" → GPT-2 loads (browser-side worker; ~500 MB, first load is slow).
4. A backend-dependent panel (logit lens / attention) returns data — this is the
   real CORS test.
5. Network tab shows requests going to `*.hf.space`, not `localhost`.

---

## 4. Still outstanding

- **Push the current `backend/` to the Space** when backend changes should
  reach the public API (§1b), and set `NEUROSCOPE_ALLOWED_MODELS` there (§1c).
- **Loom walkthrough** (3 min), linked from the README header.

---

## 5. What only Ethan can do

Anything that needs his accounts: pushing to the HF Space, changing Space
variables and secrets, accepting the Llama license, rotating the Netlify token,
recording the Loom, and publishing the blog post.

---

*Last updated: November 30, 2026 — frontend section rewritten for Netlify (the
July version described a Vercel deploy; production is Netlify); allowlist and
concurrency notes added.*
