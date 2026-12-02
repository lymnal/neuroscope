import { useMemo, useState } from "react";
import { useAnalysisStore } from "@/store/analysisStore";
import BackendLine from "./BackendLine";
import type { LogitLensResponse } from "@/lib/api";
import {
  describeToken,
  displayToken,
  formatPercent,
  lensStory,
  listWithAnd,
} from "@/lib/viz";

interface LogitLensProps {
  prompt: string;
}

/** Guesses listed per layer: the top one, then this many runners-up. */
const RUNNERS_UP = 4;

function formatLayerLabel(layer: string): string {
  if (layer === "Embed") return "embed";
  const m = layer.match(/^Layer\s+(\d+)$/);
  return m ? `L${m[1].padStart(2, "0")}` : layer;
}

export default function LogitLens({ prompt }: LogitLensProps) {
  const backendStatus = useAnalysisStore((s) => s.backendStatus);
  const backendError = useAnalysisStore((s) => s.backendError);
  const logitLensResult = useAnalysisStore((s) => s.logitLensResult);
  const runLogitLens = useAnalysisStore((s) => s.runLogitLens);

  const [isLoading, setIsLoading] = useState(false);

  const handleRun = async () => {
    setIsLoading(true);
    try {
      await runLogitLens(prompt);
    } finally {
      setIsLoading(false);
    }
  };

  const backendOk = backendStatus === "connected";

  return (
    <div className="relative overflow-hidden border border-rule bg-paper">
      <div className="atmosphere" />
      <div className="relative p-6 sm:p-10">
        <header className="mb-6 flex flex-wrap items-baseline justify-between gap-x-4 gap-y-2">
          <div>
            <h3 className="label-caps text-graphite">Logit Lens</h3>
            <p className="mt-1 font-serif text-xs italic text-slate-500">
              the model&apos;s best guess for the next word, if it stopped
              after each layer
            </p>
          </div>
          <button
            type="button"
            disabled={isLoading || !backendOk || !prompt.trim()}
            onClick={handleRun}
            className="group inline-flex items-center gap-2 font-display text-sm italic text-cerulean-light transition-colors hover:text-cerulean-light/90 disabled:cursor-not-allowed disabled:text-slate-500"
          >
            <span className="text-base leading-none" aria-hidden>
              ↪
            </span>
            <span className="border-b border-dotted border-cerulean/40 pb-px group-hover:border-cerulean-light group-disabled:border-slate-800">
              {isLoading ? "reading…" : "run logit lens"}
            </span>
          </button>
        </header>

        <BackendLine ok={backendOk} error={backendError} />

        {isLoading && (
          <p className="font-serif italic text-slate-500">
            ▍ projecting residuals through unembedding…
          </p>
        )}

        {!isLoading && logitLensResult && (
          <LensLadder predictions={logitLensResult.predictions} />
        )}

        {!isLoading && !logitLensResult && backendOk && (
          <p className="font-serif italic text-slate-500">
            run the lens to see predictions stratified by layer
          </p>
        )}
      </div>
    </div>
  );
}

/**
 * One row per layer, top to bottom in the order the model computes them.
 *
 * The previous version was a 13 × 5 grid of chips whose blue got stronger
 * with probability. Every chip had the same weight on the page, so the thing
 * the panel exists to show (the layer where the answer appears and takes
 * over) had to be found by reading sixty-five numbers. Here each layer's top
 * guess gets a bar for its probability, the final answer is the one thing in
 * colour, and the layer where it takes the lead for good is marked.
 */
function LensLadder({
  predictions,
}: {
  predictions: LogitLensResponse["predictions"];
}) {
  const { answer, story } = useMemo(() => {
    const last = predictions[predictions.length - 1];
    const finalToken = last?.top_k[0]?.token ?? null;
    return {
      answer: finalToken,
      story: finalToken === null ? null : lensStory(
              predictions,
              finalToken,
              predictions[0]?.layer === "Embed" ? 1 : 0,
            ),
    };
  }, [predictions]);

  if (answer === null || story === null) {
    return (
      <p className="font-serif italic text-slate-500">
        the backend returned no predictions for this prompt
      </p>
    );
  }

  const layerName = (i: number) => formatLayerLabel(predictions[i].layer);
  const lastIndex = predictions.length - 1;
  const { settled, ledEarlier, firstListed, rival } = story;
  const finalProb = predictions[lastIndex].top_k[0].prob;

  // Each sentence states one fact from `story` and nothing wider.
  const lead =
    settled === 0
      ? "It is the top guess at every layer."
      : settled === lastIndex
        ? `It takes the lead for good only at the last layer, ${layerName(settled)}.`
        : `It takes the lead for good at ${layerName(settled)} and holds it through the remaining ${
            lastIndex - settled
          } layer${lastIndex - settled === 1 ? "" : "s"}.`;
  const earlier =
    ledEarlier.length > 0
      ? ` It also led at ${listWithAnd(ledEarlier.map(layerName))}, and was overtaken.`
      : firstListed > 0 && firstListed < settled
        ? ` It first appears among a layer's five listed guesses at ${layerName(firstListed)}.`
        : "";

  return (
    <div>
      <p className="mb-7 max-w-[70ch] font-serif text-[0.95rem] leading-relaxed text-slate-300">
        The model&apos;s answer is{" "}
        <AnswerMark />
        <span
          className="font-mono text-[0.9em] text-graphite"
          title={describeToken(answer)}
        >
          {displayToken(answer)}
        </span>
        , at {formatPercent(finalProb)}. {lead}
        {earlier}
        {rival ? (
          <>
            {" "}
            Along the way the model was surer of{" "}
            <span
              className="font-mono text-[0.9em] text-graphite"
              title={describeToken(rival.token)}
            >
              {displayToken(rival.token)}
            </span>{" "}
            ({formatPercent(rival.prob)} at {layerName(rival.layer)}) than it
            ends up being of its answer.
          </>
        ) : null}
      </p>

      <div
        className="grid grid-cols-[2.75rem_minmax(0,1fr)] gap-x-4 border-b border-rule pb-2 label-caps text-slate-500 sm:grid-cols-[2.75rem_8.5rem_minmax(0,1fr)] lg:grid-cols-[2.75rem_8.5rem_minmax(0,1fr)_minmax(0,1.15fr)] lg:gap-x-6"
        aria-hidden
      >
        <span>layer</span>
        <span>top guess</span>
        <span className="hidden sm:block">how sure</span>
        <span className="hidden lg:block">next four guesses</span>
      </div>

      <ol>
        {predictions.map((row, i) => {
          const top = row.top_k[0];
          if (!top) return null;
          const isAnswer = top.token === answer;
          const runners = row.top_k.slice(1, 1 + RUNNERS_UP);
          const pct = Math.max(0, Math.min(1, top.prob)) * 100;
          return (
            <li key={row.layer}>
              {i === settled && settled > 0 ? (
                <div
                  className="flex items-center gap-3 pb-1 pt-3"
                  aria-hidden
                >
                  <span className="h-px w-6 bg-vermillion/50" />
                  <span className="font-serif text-xs italic text-slate-300">
                    the answer takes the lead for good here
                  </span>
                  <span className="h-px flex-1 bg-vermillion/50" />
                </div>
              ) : null}
              <div
                className="grid grid-cols-[2.75rem_minmax(0,1fr)] items-center gap-x-4 gap-y-1 border-b border-rule/40 py-2 transition-colors hover:bg-white/[0.025] sm:grid-cols-[2.75rem_8.5rem_minmax(0,1fr)] lg:grid-cols-[2.75rem_8.5rem_minmax(0,1fr)_minmax(0,1.15fr)] lg:gap-x-6"
                aria-label={`${formatLayerLabel(row.layer)}: top guess ${displayToken(
                  top.token,
                )}, ${formatPercent(top.prob)}`}
              >
                <span className="font-mono text-xs text-slate-400">
                  {formatLayerLabel(row.layer)}
                </span>

                <span
                  className={
                    "flex min-w-0 items-baseline font-mono text-sm " +
                    (isAnswer ? "text-graphite" : "text-slate-400")
                  }
                  title={`${describeToken(top.token)} · ${(top.prob * 100).toFixed(1)}%`}
                >
                  {isAnswer ? <AnswerMark /> : null}
                  <span className="truncate">{displayToken(top.token)}</span>
                </span>

                {/* The bar. pr leaves room for the figure past a full bar. */}
                <div className="col-span-2 pr-12 sm:col-span-1">
                  <div className="relative h-5">
                    <span
                      className={
                        "absolute left-0 top-1/2 h-2 -translate-y-1/2 rounded-r-[4px] " +
                        (isAnswer ? "bg-vermillion" : "bg-slate-600")
                      }
                      style={{ width: `max(2px, ${pct}%)` }}
                    />
                    <span
                      className="absolute top-1/2 -translate-y-1/2 pl-2 font-mono text-[0.7rem] tabular-nums text-slate-400"
                      style={{ left: `${pct}%` }}
                    >
                      {formatPercent(top.prob)}
                    </span>
                  </div>
                </div>

                <span className="col-span-2 flex flex-wrap gap-x-4 gap-y-0.5 font-mono text-[0.72rem] text-slate-500 sm:col-span-3 lg:col-span-1">
                  {runners.map((guess, k) => {
                    const hit = guess.token === answer;
                    return (
                      <span
                        key={k}
                        className="inline-flex items-baseline whitespace-nowrap"
                        title={`#${k + 2} · ${describeToken(guess.token)} · ${(
                          guess.prob * 100
                        ).toFixed(1)}%`}
                      >
                        {hit ? <AnswerMark /> : null}
                        <span className={hit ? "text-slate-200" : ""}>
                          {displayToken(guess.token)}
                        </span>
                        <span className="pl-1.5 tabular-nums text-slate-600">
                          {formatPercent(guess.prob)}
                        </span>
                      </span>
                    );
                  })}
                </span>
              </div>
            </li>
          );
        })}
      </ol>

      <p className="mt-5 flex flex-wrap items-center gap-x-6 gap-y-1 font-serif text-xs italic text-slate-500">
        <span className="inline-flex items-center gap-2">
          <span className="h-2 w-5 rounded-r-[4px] bg-vermillion" aria-hidden />
          the final answer
        </span>
        <span className="inline-flex items-center gap-2">
          <span className="h-2 w-5 rounded-r-[4px] bg-slate-600" aria-hidden />
          some other word
        </span>
        <span>bar length is the probability of that layer&apos;s top guess</span>
      </p>
    </div>
  );
}

/** The dot that marks the final answer wherever it appears. */
function AnswerMark() {
  return (
    <span
      aria-hidden
      className="mr-1.5 inline-block h-1.5 w-1.5 flex-shrink-0 -translate-y-[0.15em] rounded-full bg-vermillion"
    />
  );
}
