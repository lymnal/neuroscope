import { useState, type ReactNode } from "react";
import { useAnalysisStore } from "@/store/analysisStore";
import { analysisOrigin } from "@/lib/api";

/**
 * The first thing on the page: a sentence, and three questions to ask of it.
 *
 * The page used to open on two columns of prose and then a request to
 * download 500 MB, although five of its seven sections need no download. A
 * first-time visitor had to read to the bottom of the intro, load a model,
 * scroll to a section and find that section's own button before anything
 * happened. Here the sentence is editable at once, each question is one
 * press, and the download is the third choice with its cost written on it.
 */

export const EXAMPLES: { label: string; prompt: string; note: string }[] = [
  {
    label: "a fact",
    prompt: "The Eiffel Tower is located in",
    note: "does it know where?",
  },
  {
    label: "a sentence that repeats",
    prompt:
      "The quick brown fox jumps over the lazy dog. The quick brown fox jumps over the",
    note: "watch it look back at the first time",
  },
  {
    label: "who gets the drink",
    prompt:
      "When Mary and John went to the store, John gave a drink to",
    note: "it has to keep two names apart",
  },
];

type ModelStatus = "idle" | "loading" | "ready" | "error";

interface StartHereProps {
  prompt: string;
  onPromptChange: (value: string) => void;
  modelStatus: ModelStatus;
  loadProgress: number;
  onLoadModel: () => void;
  onGenerate: () => void;
  isGenerating: boolean;
  backendReady: boolean;
}

function jumpTo(id: string) {
  const reduce =
    typeof window.matchMedia === "function" &&
    window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  document
    .getElementById(id)
    ?.scrollIntoView({ behavior: reduce ? "auto" : "smooth", block: "start" });
}

export default function StartHere({
  prompt,
  onPromptChange,
  modelStatus,
  loadProgress,
  onLoadModel,
  onGenerate,
  isGenerating,
  backendReady,
}: StartHereProps) {
  const readAttention = useAnalysisStore((s) => s.readAttention);
  const runLogitLens = useAnalysisStore((s) => s.runLogitLens);
  const backendAllHeads = useAnalysisStore((s) => s.backendAllHeads);
  const backendStatus = useAnalysisStore((s) => s.backendStatus);

  const [busy, setBusy] = useState<"attention" | "lens" | null>(null);
  const hasPrompt = prompt.trim().length > 0;

  const askAttention = async () => {
    // A backend that answers one head at a time has nothing to read in one
    // go; the section itself explains and offers the per-head read.
    if (backendAllHeads !== true) {
      jumpTo("sec-attention");
      return;
    }
    setBusy("attention");
    try {
      await readAttention(prompt);
    } finally {
      setBusy(null);
    }
    // Declining the send leaves the visitor where they were.
    const s = useAnalysisStore.getState();
    if (s.headGrid !== null && s.attentionPrompt === prompt) {
      jumpTo("sec-attention");
    }
  };

  const askLens = async () => {
    const before = useAnalysisStore.getState().logitLensResult;
    setBusy("lens");
    try {
      await runLogitLens(prompt);
    } finally {
      setBusy(null);
    }
    if (useAnalysisStore.getState().logitLensResult !== before) {
      jumpTo("sec-logit-lens");
    }
  };

  const write = () => {
    if (modelStatus === "ready") {
      onGenerate();
      jumpTo("sec-generation");
    } else {
      onLoadModel();
    }
  };

  const serverWaiting = !backendReady;
  const serverNote =
    backendStatus === "disconnected"
      ? "the analysis server is unreachable right now"
      : "the analysis server is waking up, usually under a minute";

  return (
    <div>
      <div className="relative mb-4">
        <label
          htmlFor="start-prompt"
          className="label-caps absolute -top-3 left-0 bg-ink px-2 text-slate-500"
        >
          your sentence
        </label>
        <textarea
          id="start-prompt"
          value={prompt}
          onChange={(e) => onPromptChange(e.target.value)}
          rows={3}
          className="w-full resize-none border border-rule bg-paper px-5 py-4 font-mono text-base leading-relaxed text-graphite placeholder:italic placeholder:text-slate-600 focus:border-vermillion focus:outline-none"
          placeholder="type the start of a sentence…"
        />
      </div>

      <div className="mb-9 flex flex-wrap items-baseline gap-x-3 gap-y-2">
        <span className="font-serif text-sm italic text-slate-500">
          or try
        </span>
        {EXAMPLES.map((example) => {
          const active = example.prompt === prompt;
          return (
            <button
              key={example.label}
              type="button"
              title={example.note}
              aria-pressed={active}
              onClick={() => onPromptChange(example.prompt)}
              className={
                "border px-3 py-1.5 font-serif text-sm transition-colors focus:outline-none focus-visible:ring-2 focus-visible:ring-cerulean-light " +
                (active
                  ? "border-slate-400 text-graphite"
                  : "border-rule text-slate-400 hover:border-slate-500 hover:text-graphite")
              }
            >
              {example.label}
            </button>
          );
        })}
      </div>

      <p className="label-caps mb-4 text-slate-500">Then ask one of these</p>
      <div className="grid gap-4 md:grid-cols-3">
        <Choice
          question="Where does each word look?"
          answer="A map of the model's 144 attention heads, and the words each one links."
          where="§III · asks the server"
          action={busy === "attention" ? "reading…" : "show me"}
          disabled={serverWaiting || !hasPrompt || busy !== null}
          onClick={askAttention}
          accent="cerulean"
        />
        <Choice
          question="What is it about to say?"
          answer="Its best guess for the next word after each of its 12 layers."
          where="§IV · asks the server"
          action={busy === "lens" ? "reading…" : "show me"}
          disabled={serverWaiting || !hasPrompt || busy !== null}
          onClick={askLens}
          accent="cerulean"
        />
        <Choice
          question="Let it finish the sentence"
          answer={
            modelStatus === "ready"
              ? "GPT-2 writes the next ten words here, on your device."
              : "GPT-2 runs on your device. First it downloads once, about 500 MB."
          }
          where="§II · stays in this tab"
          action={
            modelStatus === "ready"
              ? isGenerating
                ? "writing…"
                : "write"
              : modelStatus === "loading"
                ? `downloading… ${loadProgress.toFixed(0)}%`
                : modelStatus === "error"
                  ? "download failed · try again"
                  : "download GPT-2 · 500 MB"
          }
          disabled={
            modelStatus === "loading" ||
            isGenerating ||
            (modelStatus === "ready" && !hasPrompt)
          }
          onClick={write}
          accent="vermillion"
        >
          {modelStatus === "loading" ? (
            <div className="mt-3 h-px w-full overflow-hidden bg-rule">
              <div
                className="h-full bg-vermillion-light transition-all duration-300"
                style={{ width: `${loadProgress}%` }}
              />
            </div>
          ) : null}
        </Choice>
      </div>

      <p className="mt-5 max-w-[78ch] font-serif text-sm leading-relaxed text-slate-500">
        {serverWaiting ? (
          <span className="text-amber-300/80">
            The first two are not ready yet: {serverNote}.{" "}
          </span>
        ) : null}
        The first two send your sentence to <code>{analysisOrigin()}</code>,
        and the page asks you before each send. The third never leaves this
        tab.
      </p>
    </div>
  );
}

function Choice({
  question,
  answer,
  where,
  action,
  disabled,
  onClick,
  accent,
  children,
}: {
  question: string;
  answer: string;
  where: string;
  action: string;
  disabled: boolean;
  onClick: () => void;
  accent: "cerulean" | "vermillion";
  children?: ReactNode;
}) {
  const tone =
    accent === "cerulean"
      ? "text-cerulean-light border-cerulean/40 group-hover:border-cerulean-light"
      : "text-vermillion-light border-vermillion/40 group-hover:border-vermillion-light";
  return (
    <button
      type="button"
      onClick={onClick}
      disabled={disabled}
      className="group flex h-full flex-col border border-rule bg-paper/40 px-5 py-5 text-left transition-colors hover:border-slate-500 focus:outline-none focus-visible:ring-2 focus-visible:ring-cerulean-light disabled:cursor-not-allowed disabled:opacity-55 disabled:hover:border-rule"
    >
      <span className="font-display text-lg leading-snug text-graphite">
        {question}
      </span>
      <span className="mt-2 font-serif text-sm leading-relaxed text-slate-400">
        {answer}
      </span>
      <span className="mt-auto flex flex-wrap items-baseline justify-between gap-x-3 gap-y-1 pt-5">
        <span
          className={
            "border-b border-dotted pb-px font-display text-base italic " + tone
          }
        >
          <span aria-hidden className="mr-1.5 not-italic">
            ↪
          </span>
          {action}
        </span>
        <span className="font-mono text-[0.7rem] text-slate-500">{where}</span>
      </span>
      {children}
    </button>
  );
}
