import { useEffect, useState, type ReactNode } from "react";
import { useModelStore } from "./store/modelStore";
import { useAnalysisStore } from "./store/analysisStore";
import AttentionHeatmap from "./components/AttentionHeatmap";
import HeadGrid from "./components/HeadGrid";
import LogitLens from "./components/LogitLens";
import TokenImportance from "./components/TokenImportance";
import SteeringPanel from "./components/SteeringPanel";
import RefusalBenchLeaderboard from "./components/RefusalBenchLeaderboard";
import WelcomeDeck from "./components/WelcomeDeck";
import SectionNav, { type NavSection } from "./components/SectionNav";
import DefinedTerm from "./components/DefinedTerm";
import TryThis from "./components/TryThis";
import ErrorBoundary from "./components/ErrorBoundary";
import { analysisOrigin, getRefusalPairs } from "./lib/api";
import type { TensorWithMetadata } from "./engine/types";

// GitHub URL for the durable lessons; lessonHref on DefinedTerm jumps the
// curious reader to the relevant chapter without leaving the manuscript.
const LESSON_BASE =
  "https://github.com/lymnal/neuroscope/blob/main/docs/lessons";

const ALL_BENCH_TECHNIQUES = [
  "arditi",
  "cheng",
  "cosmic",
  "herring",
  "maskey",
  "wollschlager",
];

interface TelemetryData {
  tokenIds: number[];
  /** Tokens the model wrote, when the worker reports it. */
  newTokenCount?: number;
  /** Wall-clock time of the generation call, in milliseconds. */
  elapsedMs: number;
  attentions?: TensorWithMetadata[];
  hiddenStates?: TensorWithMetadata[];
}

function computeTelemetryStats(t: TelemetryData | null) {
  if (!t) return null;
  const aCount = t.attentions?.length ?? 0;
  const hCount = t.hiddenStates?.length ?? 0;
  const layers = new Set([
    ...(t.attentions?.map((x) => x.layer) ?? []),
    ...(t.hiddenStates?.map((x) => x.layer) ?? []),
  ]).size;
  const steps = new Set([
    ...(t.attentions?.map((x) => x.step) ?? []),
    ...(t.hiddenStates?.map((x) => x.step) ?? []),
  ]).size;
  const aMB =
    t.attentions?.reduce((s, x) => s + x.data.byteLength / 1048576, 0) ?? 0;
  const hMB =
    t.hiddenStates?.reduce((s, x) => s + x.data.byteLength / 1048576, 0) ?? 0;
  const tokens = t.tokenIds?.length ?? 0;
  const written = t.newTokenCount ?? null;
  return {
    tokens,
    written,
    promptTokens: written === null ? null : tokens - written,
    seconds: t.elapsedMs / 1000,
    attn: aCount,
    hidden: hCount,
    layers,
    steps,
    totalMB: Number((aMB + hMB).toFixed(2)),
  };
}

export default function App() {
  const [prompt, setPrompt] = useState("The Eiffel Tower is located in");
  const [genText, setGenText] = useState("");
  // The prompt the text on screen continues. The box above can be edited
  // afterwards, and the output must not then claim to follow the new text.
  const [genPrompt, setGenPrompt] = useState("");
  const [telemetry, setTelemetry] = useState<TelemetryData | null>(null);
  const [isGenerating, setIsGenerating] = useState(false);

  const {
    status,
    loadProgress,
    initWorker,
    disposeWorker,
    loadModel,
    generate,
  } = useModelStore();
  const analyze = useAnalysisStore((s) => s.analyze);
  const checkBackend = useAnalysisStore((s) => s.checkBackend);
  const backendStatus = useAnalysisStore((s) => s.backendStatus);
  const backendModel = useAnalysisStore((s) => s.backendModel);
  const backendError = useAnalysisStore((s) => s.backendError);
  const steeringLayer = useAnalysisStore((s) => s.steeringLayer);

  const [refusalHarmful, setRefusalHarmful] = useState<string[]>([]);
  const [refusalHarmless, setRefusalHarmless] = useState<string[]>([]);

  useEffect(() => {
    initWorker();
    checkBackend();
    // Terminating on unmount is what makes this effect safe to run twice.
    // Without it, StrictMode's deliberate double-invoke left an orphaned
    // Worker per mount — each holding its own transformers.js instance, and
    // each able to fire onerror into shared store state after being abandoned.
    return () => disposeWorker();
  }, [initWorker, disposeWorker, checkBackend]);

  useEffect(() => {
    // Fetch refusal pairs once the backend is reachable. The endpoint
    // returns count=0 until backend/refusal_pairs.py is populated by
    // running backend/scripts/build_refusal_pairs.py locally.
    if (backendStatus !== "connected") return;
    if (refusalHarmful.length > 0 || refusalHarmless.length > 0) return;
    getRefusalPairs()
      .then((res) => {
        setRefusalHarmful(res.pairs.map((p) => p.harmful));
        setRefusalHarmless(res.pairs.map((p) => p.harmless));
      })
      .catch(() => {
        // Endpoint may 404 on older deploys or return empty before
        // population; surface the empty-state UI either way.
      });
  }, [backendStatus, refusalHarmful.length, refusalHarmless.length]);

  const handleGenerate = async () => {
    if (status !== "ready") return;
    setIsGenerating(true);
    setGenText("");
    setTelemetry(null);
    try {
      const startedAt = performance.now();
      const result = await generate(prompt);
      setGenPrompt(prompt);
      setGenText(result.text);
      setTelemetry({
        tokenIds: result.tokenIds,
        newTokenCount: result.newTokenCount,
        elapsedMs: performance.now() - startedAt,
        attentions: result.attentions,
        hiddenStates: result.hiddenStates,
      });
      analyze(result);
    } catch (e) {
      console.error("Generation error:", e);
      setGenText("");
    } finally {
      setIsGenerating(false);
    }
  };

  const stats = computeTelemetryStats(telemetry);

  // Prerequisites, stated once and reused by both the nav and the section
  // headers so the two can't drift apart.
  //
  // The split that matters to a first-time reader: only I–II need the 500 MB
  // browser model. III–VI run on the backend, and VII reads a cached artifact,
  // so five of the seven sections are usable before downloading anything.
  // (III was listed with the browser sections until it turned out the browser
  // model returns no attention; it now reads it from the backend.)
  const modelReady = status === "ready";
  const hasRun = telemetry !== null;
  const backendReady = backendStatus === "connected";

  const needsModel = modelReady ? undefined : "load GPT-2 — the button above";
  const needsRun = hasRun ? undefined : "press generate in §I";
  const needsBackend = backendReady
    ? undefined
    : "the analysis backend to wake up";

  const navSections: NavSection[] = [
    { id: "sec-prompt", number: "I", label: "Prompt", blockedBy: needsModel },
    {
      id: "sec-generation",
      number: "II",
      label: "Generation",
      blockedBy: needsRun,
    },
    {
      id: "sec-attention",
      number: "III",
      label: "Attention",
      blockedBy: needsBackend,
    },
    {
      id: "sec-logit-lens",
      number: "IV",
      label: "Layer Predictions",
      blockedBy: needsBackend,
    },
    {
      id: "sec-gradients",
      number: "V",
      label: "Token Importance",
      blockedBy: needsBackend,
    },
    {
      id: "sec-steering",
      number: "VI",
      label: "Intervention",
      blockedBy: needsBackend,
    },
    {
      id: "sec-bench",
      number: "VII",
      label: "Refusal Bench",
      blockedBy: undefined,
    },
  ];

  return (
    <div className="relative min-h-screen overflow-x-hidden bg-ink font-serif text-graphite">
      <div className="atmosphere" />

      <main className="relative mx-auto max-w-[88rem] px-6 pb-32 pt-12 sm:px-10 lg:px-16">
        <Masthead
          modelStatus={status}
          backendStatus={backendStatus}
          backendModel={backendModel}
        />

        <WelcomeDeck />

        <SectionNav sections={navSections} />

        <LoadGate
          modelStatus={status}
          loadProgress={loadProgress}
          onLoadModel={() => loadModel("Xenova/gpt2")}
        />

        {backendError && backendStatus !== "waking" && (
          <div className="mb-16 border-l-2 border-amber-500/60 bg-paper/30 px-5 py-4">
            <p className="font-serif text-sm italic leading-relaxed text-slate-400">
              <span className="not-italic font-display text-amber-400">
                Backend notice ·{" "}
              </span>
              {backendError}
            </p>
          </div>
        )}

        <Section
          id="sec-prompt"
          number="I"
          title="Prompt"
          blockedBy={needsModel}
          tryThis={{
            hint: "type 'The Eiffel Tower is located in' and press generate",
            outcome:
              "everything downstream — attention heads, layer-by-layer predictions, ablations — keys off this one sentence",
          }}
        >
          <PromptInput value={prompt} onChange={setPrompt} />
          <PrimaryAction
            onClick={handleGenerate}
            disabled={status !== "ready" || isGenerating}
            loading={isGenerating}
          >
            {status !== "ready"
              ? "load the model to enable inference"
              : isGenerating
                ? "running inference"
                : "generate & analyze in this tab"}
          </PrimaryAction>
        </Section>

        {/* Always rendered. Gating this on `genText || stats` meant a
            first-time visitor read I, III, IV, V… and reasonably concluded a
            section had failed to load. It now shows its own empty state. */}
        <Section
          id="sec-generation"
          number="II"
          title="Generation"
          blockedBy={needsRun}
          tryThis={{
            hint: "read on from your prompt",
            outcome:
              "the bright words are the model's, written one token at a time in this tab. Nothing in this section leaves your device.",
          }}
        >
          <GenerationView
            prompt={genPrompt}
            text={genText}
            stats={stats}
            running={isGenerating}
          />
        </Section>

        <Section
          id="sec-attention"
          number="III"
          blockedBy={needsBackend}
          title={
            <DefinedTerm
              definition="How each token in your prompt 'looks at' the others to decide what to write next. A GPT-2 model has 12 layers × 12 heads = 144 of these patterns running in parallel; some specialise in copying, some in tracking position, some are full induction circuits."
              lessonHref={`${LESSON_BASE}/01-residual-streams.md`}
              lessonLabel="→ Lesson 01 · residual streams"
            >
              Attention
            </DefinedTerm>
          }
          tryThis={{
            hint: "read attention, then click a blue square",
            outcome:
              "blue squares are heads that follow the previous word. The panel beside the map shows where each word looks through the head you picked. Then try a prompt that says the same thing twice: red stars mark the heads that look back at what came next the first time.",
          }}
        >
          <p className="mb-3 font-serif text-sm text-slate-400">
            Reading attention sends your prompt to <code>{analysisOrigin()}</code>.
          </p>
          <div className="grid grid-cols-1 gap-10 xl:grid-cols-[1fr_1.15fr]">
            <HeadGrid prompt={prompt} />
            <AttentionHeatmap prompt={prompt} />
          </div>
        </Section>

        <Section
          id="sec-logit-lens"
          number="IV"
          blockedBy={needsBackend}
          title={
            <DefinedTerm
              definition="What the model would predict next if you halted it at each layer. The trick: multiply the residual stream at layer L by the unembedding matrix, see what tokens come out top. Early layers usually say 'the'; later layers converge on the actual answer."
              lessonHref={`${LESSON_BASE}/01-residual-streams.md`}
              lessonLabel="→ Lesson 01 · residual streams"
            >
              Layer Predictions
            </DefinedTerm>
          }
          tryThis={{
            hint: "run the lens and read down the layers",
            outcome:
              "each row is the model's best guess had it stopped there. The coloured bars are its final answer; watch where they start, and how sure it was of something else on the way. nostalgebraist introduced this view in 2020.",
          }}
        >
          <p className="mb-3 font-serif text-sm text-slate-400">
            Logit lens sends your prompt to <code>{analysisOrigin()}</code>.
          </p>
          <LogitLens prompt={prompt} />
        </Section>

        <Section
          id="sec-gradients"
          number="V"
          blockedBy={needsBackend}
          title={
            <DefinedTerm
              definition="Which tokens in your prompt most influence a target prediction. Computed from the gradient of the target's log-probability with respect to each token's embedding. High-gradient tokens are the levers a clever attack would pull."
              lessonHref={`${LESSON_BASE}/03-direction-extraction.md`}
              lessonLabel="→ Lesson 03 · direction extraction"
            >
              Token Importance
            </DefinedTerm>
          }
          tryThis={{
            hint: "type ' Paris' (with the leading space) as the target token",
            outcome:
              "the tallest bars stand over the pieces of 'Eiffel Tower'. Those are the words an attack on this prediction would change first.",
          }}
        >
          <p className="mb-3 font-serif text-sm text-slate-400">
            Token importance sends your prompt and target token to <code>{analysisOrigin()}</code>.
          </p>
          <TokenImportance prompt={prompt} />
        </Section>

        <Section
          id="sec-steering"
          number="VI"
          title="Intervention"
          blockedBy={needsBackend}
          tryThis={{
            hint: "extract a direction, then generate at a positive and a negative α",
            outcome:
              "the direction is added to the model's internal state at one layer, scaled by α. The two texts are shown with the point where they part marked.",
          }}
        >
          <p className="mb-3 font-serif text-sm text-slate-400">
            Computing a vector sends the example pairs and layer. Steering and ablation send your prompt, vector and settings to <code>{analysisOrigin()}</code>.
          </p>
          <SteeringPanel prompt={prompt} />
        </Section>

        <Section
          id="sec-bench"
          number="VII"
          title={
            <DefinedTerm
              definition="A head-to-head comparison of six published methods for stripping a safety-trained model of its refusal. The bench scores each method on two axes: does the model stop saying 'I refuse' (Δ refusal rate) and does its internal sense that the request is harmful actually disappear (Δ AUC, a probe-based measurement)."
              lessonHref={`${LESSON_BASE}/07-what-the-bench-measures.md`}
              lessonLabel="→ Lesson 07 · what the bench measures"
            >
              Refusal Bench
            </DefinedTerm>
          }
          tryThis={{
            // The rows below are a cached local run, not something the visitor
            // can reproduce here: the deployed backend is free-tier CPU, where
            // /refusal-bench times out on the heavier techniques (see
            // docs/DEPLOYMENT.md §1e). Promising "six rows render" from a click
            // was a claim the deploy cannot keep.
            hint: "read down the table",
            outcome:
              "where Δ refusal rate is big but Δ AUC is small, the method only suppressed speech, not understanding. 'Run bench' re-runs live against a local backend; on the free CPU deploy the heavier techniques time out.",
          }}
        >
          <p className="mb-3 font-serif text-sm text-slate-400">
            The displayed results are cached. A live run sends the selected prompt sets and settings to <code>{analysisOrigin()}</code>.
          </p>
          <RefusalBenchLeaderboard
            layer={steeringLayer}
            harmfulPrompts={refusalHarmful}
            harmlessPrompts={refusalHarmless}
            techniqueNames={ALL_BENCH_TECHNIQUES}
          />
        </Section>

        <Colophon />
      </main>
    </div>
  );
}

// ──────────────────────────────────────────────────────────────
// Masthead — wordmark + tagline + connection status + load CTA
// ──────────────────────────────────────────────────────────────

interface MastheadProps {
  modelStatus: "idle" | "loading" | "ready" | "error";
  backendStatus: "unknown" | "waking" | "connected" | "disconnected";
  backendModel: string | null;
}

function Masthead({ modelStatus, backendStatus, backendModel }: MastheadProps) {
  return (
    <header className="mb-12">
      <div className="flex flex-col items-start gap-2">
        <span className="label-caps text-vermillion">
          Mechanistic Interpretability
          <span className="px-2 text-slate-700">·</span>
          <span className="text-slate-500">An Open Workbench</span>
        </span>

        <h1
          className="font-display text-[3.25rem] leading-[0.95] tracking-[-0.01em] text-graphite sm:text-[4.5rem]"
          style={{ fontVariationSettings: '"opsz" 144, "SOFT" 30' }}
        >
          NeuroScope
          <span className="font-display italic text-vermillion">.</span>
        </h1>

        <p className="mt-3 max-w-2xl font-serif text-base italic leading-relaxed text-slate-400 sm:text-lg">
          A browser-resident reading room for GPT-2&apos;s internals — extract
          activations, project them out, watch the model change its mind.
        </p>
      </div>

      <div className="mt-8 flex flex-wrap items-center gap-x-8 gap-y-3 border-t border-rule pt-5">
        <StatusInline
          label="Browser model"
          status={
            modelStatus === "ready"
              ? "good"
              : modelStatus === "loading"
                ? "pending"
                : modelStatus === "error"
                  ? "down"
                  : "idle"
          }
          detail={
            modelStatus === "ready"
              ? "gpt2 · 124M · loaded"
              : modelStatus === "loading"
                ? "downloading…"
                : modelStatus === "error"
                  ? "load failed"
                  : "not loaded"
          }
        />
        <StatusInline
          label="Backend"
          status={
            backendStatus === "connected" && backendModel
              ? "good"
              : backendStatus === "connected" || backendStatus === "waking"
                ? "pending"
                : backendStatus === "unknown"
                  ? "pending"
                  : "down"
          }
          detail={
            backendStatus === "connected" && backendModel
              ? `transformerlens · ${backendModel}`
              : backendStatus === "connected"
                ? "up · no model"
                : backendStatus === "waking"
                  ? "waking the space…"
                  : backendStatus === "disconnected"
                    ? "unreachable"
                    : "checking…"
          }
        />
      </div>
    </header>
  );
}

// ──────────────────────────────────────────────────────────────
// LoadGate — the one action a newcomer must take, made unmissable
//
// This used to be a 13px text link in the top-right corner of the status
// row: the highest-stakes control on the page styled as the lowest-priority
// one, with no hint that clicking it pulls ~500 MB. Everything below §I is
// inert until it is pressed, so it now sits in the reading column at full
// width and says what it costs before you commit.
// ──────────────────────────────────────────────────────────────

function LoadGate({
  modelStatus,
  loadProgress,
  onLoadModel,
}: {
  modelStatus: "idle" | "loading" | "ready" | "error";
  loadProgress: number;
  onLoadModel: () => void;
}) {
  if (modelStatus === "ready") return null;

  return (
    <div className="mb-16 border border-rule bg-paper/40 px-6 py-6 sm:px-8 sm:py-7">
      {modelStatus === "idle" && (
        <div className="flex flex-col gap-4 sm:flex-row sm:items-center sm:justify-between">
          <div className="max-w-xl">
            <p className="font-display text-lg text-graphite">
              Start here — load GPT-2 into this browser tab.
            </p>
            <p className="mt-1.5 font-serif text-sm italic leading-relaxed text-slate-400">
              A one-time ~500 MB download, cached by the browser afterwards.
              Usually 30&nbsp;s–2&nbsp;min. Generation in §I–II processes your
              prompt on this device, in WebAssembly.
            </p>
            {/* The download gates §I–II only. Without saying so, a first-time
                reader meets a 500 MB wall in front of a page whose headline
                result needs no download at all — and some of them leave. */}
            <p className="mt-3 font-serif text-sm leading-relaxed text-slate-500">
              Not now?{" "}
              <a
                href="#sec-logit-lens"
                className="text-slate-400 underline decoration-slate-700 underline-offset-4 hover:text-vermillion-light"
              >
                §IV–VI
              </a>{" "}
              run on the analysis backend instead, and{" "}
              <a
                href="#sec-bench"
                className="text-slate-400 underline decoration-slate-700 underline-offset-4 hover:text-vermillion-light"
              >
                §VII — the refusal bench
              </a>{" "}
              is already on this page. The download only gates §I–II.
            </p>
          </div>
          <button
            type="button"
            onClick={onLoadModel}
            className="group inline-flex flex-shrink-0 items-center gap-2 border border-vermillion/50 px-5 py-3 font-display text-base text-vermillion-light transition-colors hover:border-vermillion-light hover:bg-vermillion/10"
          >
            <span className="text-lg leading-none" aria-hidden>
              ↪
            </span>
            load gpt-2 · 124M
          </button>
        </div>
      )}

      {modelStatus === "loading" && (
        <div>
          <div className="flex items-baseline justify-between gap-4">
            <p className="font-display text-lg text-graphite">
              Downloading GPT-2 weights…
            </p>
            <span className="font-mono text-sm tabular-nums text-cerulean-light">
              {loadProgress.toFixed(0)}%
            </span>
          </div>
          <div className="mt-4 h-px w-full overflow-hidden bg-rule">
            <div
              className="h-full bg-cerulean transition-all duration-300"
              style={{ width: `${loadProgress}%` }}
            />
          </div>
          <p className="mt-3 font-serif text-sm italic text-slate-500">
            First visit only — the browser caches the weights for next time.
          </p>
        </div>
      )}

      {modelStatus === "error" && (
        <div className="flex flex-col gap-4 sm:flex-row sm:items-center sm:justify-between">
          <div className="max-w-xl">
            <p className="font-display text-lg text-vermillion-light">
              The model failed to load.
            </p>
            <p className="mt-1.5 font-serif text-sm italic leading-relaxed text-slate-400">
              This usually means the download was interrupted or the tab ran
              out of memory. The model runs in WebAssembly, which every current
              browser supports. Everything below that reads from the backend or
              the cached bench still works.
            </p>
          </div>
          <button
            type="button"
            onClick={onLoadModel}
            className="group inline-flex flex-shrink-0 items-center gap-2 border border-rule px-5 py-3 font-display text-base text-slate-300 transition-colors hover:border-vermillion-light hover:text-vermillion-light"
          >
            retry
          </button>
        </div>
      )}
    </div>
  );
}

function StatusInline({
  label,
  status,
  detail,
}: {
  label: string;
  /** "idle" is a state nobody has to worry about: nothing asked for yet. */
  status: "good" | "pending" | "down" | "idle";
  detail: string;
}) {
  // Red is kept for things that went wrong. "Not loaded" is how every visit
  // starts, and a red dot beside it told first-time visitors the page was
  // broken before they had done anything.
  const dotColor =
    status === "good"
      ? "bg-emerald-400"
      : status === "pending"
        ? "bg-amber-400 animate-pulse"
        : status === "idle"
          ? "bg-slate-600"
          : "bg-vermillion";
  return (
    <div className="flex items-baseline gap-3">
      <span
        className={`mb-0.5 inline-block h-1.5 w-1.5 rounded-full ${dotColor}`}
      />
      <span className="label-caps text-slate-500">{label}</span>
      <span className="font-mono text-xs text-slate-300">{detail}</span>
    </div>
  );
}

// ──────────────────────────────────────────────────────────────
// Section — Roman numeral + serif title + flex hairline
// ──────────────────────────────────────────────────────────────

function Section({
  id,
  number,
  title,
  tryThis,
  blockedBy,
  children,
}: {
  id: string;
  number: string;
  title: ReactNode;
  /** Optional editor-whisper line under the title — see TryThis component. */
  tryThis?: { hint: string; outcome?: string };
  /**
   * What the reader has to do before this section can produce anything. Shown
   * as a prerequisite line under the title. Previously each panel just rendered
   * its own empty state ("run inference to capture activations"), which says
   * what is missing but not how to get it.
   */
  blockedBy?: string;
  children: ReactNode;
}) {
  return (
    // scroll-mt clears the sticky nav so a jumped-to heading isn't hidden
    // underneath it.
    <section id={id} className="mb-20 scroll-mt-20">
      <header
        className={
          tryThis
            ? "mb-2 flex items-baseline gap-5"
            : "mb-8 flex items-baseline gap-5"
        }
      >
        <span className="font-display text-2xl italic text-vermillion">
          {number}.
        </span>
        <h2 className="font-display text-2xl tracking-tight text-graphite">
          {title}
        </h2>
        <span className="rule-flex" />
      </header>
      {tryThis ? (
        <TryThis
          hint={tryThis.hint}
          outcome={tryThis.outcome}
          className={blockedBy ? "mb-2 ml-9" : "mb-8 ml-9"}
        />
      ) : null}
      {blockedBy ? (
        <p className="mb-8 ml-9 font-mono text-xs uppercase tracking-[0.18em] text-slate-500">
          <span className="text-slate-400">needs first ·</span> {blockedBy}
        </p>
      ) : null}
      {/* Per-section rather than per-app: a throw in the attention heatmap
          should not take the bench table down with it. */}
      <ErrorBoundary section={`Section ${number}`}>{children}</ErrorBoundary>
    </section>
  );
}

// ──────────────────────────────────────────────────────────────
// Prompt — large editorial textarea
// ──────────────────────────────────────────────────────────────

function PromptInput({
  value,
  onChange,
}: {
  value: string;
  onChange: (v: string) => void;
}) {
  return (
    <div className="relative mb-6">
      <span className="label-caps absolute -top-3 left-0 bg-ink px-2 text-slate-500">
        prompt
      </span>
      <textarea
        value={value}
        onChange={(e) => onChange(e.target.value)}
        rows={3}
        className="w-full resize-none border border-rule bg-paper px-5 py-4 font-mono text-base leading-relaxed text-graphite placeholder:italic placeholder:text-slate-700 focus:border-vermillion focus:outline-none"
        placeholder="type a prompt to investigate…"
      />
    </div>
  );
}

// ──────────────────────────────────────────────────────────────
// PrimaryAction — editorial text-link button
// ──────────────────────────────────────────────────────────────

function PrimaryAction({
  onClick,
  disabled,
  loading,
  children,
}: {
  onClick: () => void;
  disabled: boolean;
  loading: boolean;
  children: ReactNode;
}) {
  return (
    <button
      type="button"
      onClick={onClick}
      disabled={disabled}
      className="group inline-flex items-center gap-2 font-display text-base italic text-vermillion-light transition-colors hover:text-vermillion-light/90 disabled:cursor-not-allowed disabled:text-slate-500"
    >
      <span className="text-lg leading-none" aria-hidden>
        {loading ? "·" : "↪"}
      </span>
      <span className="border-b border-dotted border-vermillion/40 pb-px group-hover:border-vermillion-light group-disabled:border-slate-800">
        {children}
      </span>
    </button>
  );
}

// ──────────────────────────────────────────────────────────────
// GenerationView — output text + refined telemetry
// ──────────────────────────────────────────────────────────────

function GenerationView({
  prompt,
  text,
  stats,
  running,
}: {
  prompt: string;
  text: string;
  stats: ReturnType<typeof computeTelemetryStats>;
  running: boolean;
}) {
  return (
    <div className="grid grid-cols-1 gap-10 lg:grid-cols-[1.4fr_1fr]">
      <div>
        <div className="mb-4 flex items-center gap-3">
          <span className="rule-flex" />
          <span className="label-caps text-cerulean">output</span>
          <span className="rule-flex" />
        </div>
        {running ? (
          <p className="font-serif italic text-slate-500">
            ▍ writing, one token at a time…
          </p>
        ) : text ? (
          <>
            {/* The model's words only make sense read on from the prompt, so
                the prompt is printed with them, dimmed. */}
            <p className="whitespace-pre-wrap font-mono text-base leading-relaxed">
              <span className="text-slate-500">{prompt}</span>
              <span className="text-graphite">{text}</span>
            </p>
            <p className="mt-4 flex flex-wrap items-center gap-x-5 gap-y-1 font-serif text-xs italic text-slate-500">
              <span className="inline-flex items-center gap-2">
                <span className="h-2 w-2 rounded-full bg-slate-500" aria-hidden />
                your prompt
              </span>
              <span className="inline-flex items-center gap-2">
                <span className="h-2 w-2 rounded-full bg-graphite" aria-hidden />
                written by the model
              </span>
            </p>
          </>
        ) : (
          <p className="font-serif italic text-slate-500">awaiting inference</p>
        )}
      </div>

      <div>
        <div className="mb-4 flex items-center gap-3">
          <span className="rule-flex" />
          <span className="label-caps text-vermillion">telemetry</span>
          <span className="rule-flex" />
        </div>
        {stats ? (
          <>
            <dl className="grid grid-cols-2 gap-x-8 gap-y-2 font-mono text-sm">
              {stats.promptTokens !== null && stats.written !== null ? (
                <>
                  <Stat k="prompt tokens" v={stats.promptTokens} />
                  <Stat k="tokens written" v={stats.written} />
                </>
              ) : (
                <Stat k="tokens" v={stats.tokens} />
              )}
              <Stat k="time" v={`${stats.seconds.toFixed(1)} s`} />
              {stats.written ? (
                <Stat
                  k="speed"
                  v={`${(stats.written / Math.max(stats.seconds, 0.001)).toFixed(1)} tok/s`}
                />
              ) : null}
              {/* Only when the model build hands them back; the stock ONNX
                  export of GPT-2 does not, and six zeros said nothing. */}
              {stats.attn > 0 || stats.hidden > 0 ? (
                <>
                  <Stat k="layers" v={stats.layers} />
                  <Stat k="attn tensors" v={stats.attn} />
                  <Stat k="hidden tensors" v={stats.hidden} />
                  <Stat k="total memory" v={`${stats.totalMB} MB`} />
                </>
              ) : null}
            </dl>
            {stats.attn === 0 && stats.hidden === 0 ? (
              <p className="mt-4 font-serif text-xs italic leading-relaxed text-slate-500">
                This build of the model returns its next-token scores and
                nothing from inside. The panels below read the inside from the
                analysis backend.
              </p>
            ) : null}
          </>
        ) : (
          <p className="font-serif italic text-slate-500">
            run inference to see how it went
          </p>
        )}
      </div>
    </div>
  );
}

function Stat({ k, v }: { k: string; v: string | number }) {
  return (
    <>
      <dt className="text-slate-500">{k}</dt>
      <dd className="text-right tabular-nums text-graphite">{v}</dd>
    </>
  );
}

// ──────────────────────────────────────────────────────────────
// Colophon — manuscript-style footer
// ──────────────────────────────────────────────────────────────

function Colophon() {
  return (
    <footer className="mt-32 border-t border-rule pt-8">
      <div className="flex flex-wrap items-baseline justify-between gap-4 font-serif text-xs italic text-slate-500">
        <div>
          NeuroScope <span className="not-italic text-slate-700">·</span> an
          open interpretability workbench, MIT-licensed{" "}
          <span className="not-italic text-slate-700">·</span> set in Fraunces,
          Newsreader &amp; JetBrains Mono
        </div>
        <div className="font-mono not-italic">
          <a
            href="https://huggingface.co/spaces/lymnal/neuroscope-api"
            className="text-slate-400 hover:text-vermillion-light"
            target="_blank"
            rel="noreferrer"
          >
            api
          </a>
          <span className="mx-2 text-slate-700">·</span>
          <a
            href="https://github.com/lymnal/neuroscope"
            className="text-slate-400 hover:text-vermillion-light"
            target="_blank"
            rel="noreferrer"
          >
            source
          </a>
        </div>
      </div>
    </footer>
  );
}
