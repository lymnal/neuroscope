import { useMemo, useState } from "react";
import { useAnalysisStore } from "@/store/analysisStore";
import BackendLine from "./BackendLine";
import type { GradientNorm } from "@/lib/api";
import {
  describeToken,
  displayToken,
  formatPercent,
  isMarkerToken,
  listWithAnd,
  nameToken,
} from "@/lib/viz";

interface TokenImportanceProps {
  prompt: string;
}

export default function TokenImportance({ prompt }: TokenImportanceProps) {
  const [targetToken, setTargetToken] = useState("");
  const [isLoading, setIsLoading] = useState(false);

  const gradientResult = useAnalysisStore((s) => s.gradientResult);
  const backendStatus = useAnalysisStore((s) => s.backendStatus);
  const backendError = useAnalysisStore((s) => s.backendError);
  const runGradients = useAnalysisStore((s) => s.runGradients);

  const handleAnalyze = async () => {
    if (!targetToken.trim() || !prompt.trim()) return;
    setIsLoading(true);
    try {
      // Only the end is trimmed. " Paris" and "Paris" are different tokens,
      // and mid-sentence it is the one with the leading space the model
      // predicts, so a space typed at the start is part of the target.
      await runGradients(prompt, targetToken.trimEnd());
    } finally {
      setIsLoading(false);
    }
  };

  const backendOk = backendStatus === "connected";

  return (
    <div className="relative overflow-hidden border border-rule bg-paper">
      <div className="atmosphere" />
      <div className="relative p-6 sm:p-10">
        <header className="mb-6">
          <h3 className="label-caps text-graphite">Token Importance</h3>
          <p className="mt-1 font-serif text-xs italic text-slate-500">
            how hard each word of the prompt pulls on the chance of the target
            word
          </p>
        </header>

        <div className="mb-6 flex flex-wrap items-baseline gap-x-4 gap-y-3 border-b border-rule pb-5">
          <label className="label-caps text-slate-500">target token</label>
          <input
            type="text"
            value={targetToken}
            onChange={(e) => setTargetToken(e.target.value)}
            placeholder="Paris"
            className="flex-1 max-w-xs border-b border-dotted border-rule bg-transparent px-1 py-1 font-mono text-base text-graphite placeholder:italic placeholder:text-slate-700 focus:border-vermillion focus:outline-none"
          />
          <button
            type="button"
            onClick={handleAnalyze}
            disabled={
              isLoading || !targetToken.trim() || !prompt.trim() || !backendOk
            }
            className="group inline-flex items-center gap-2 font-display text-sm italic text-vermillion-light transition-colors hover:text-vermillion-light/90 disabled:cursor-not-allowed disabled:text-slate-500"
          >
            <span className="text-base leading-none" aria-hidden>
              ↪
            </span>
            <span className="border-b border-dotted border-vermillion/40 pb-px group-hover:border-vermillion-light group-disabled:border-slate-800">
              {isLoading ? "computing…" : "compute gradients"}
            </span>
          </button>
        </div>

        <BackendLine ok={backendOk} error={backendError} />

        {isLoading && (
          <p className="font-serif italic text-slate-500">
            ▍ backpropagating through 12 layers…
          </p>
        )}

        {!isLoading && gradientResult !== null && (
          <ImportanceChart
            entries={gradientResult.gradient_norms}
            target={gradientResult.target_token}
          />
        )}

        {!isLoading &&
          gradientResult === null &&
          !backendError &&
          backendOk && (
            <p className="font-serif italic text-slate-500">
              enter a target token to see which input positions most influence
              it
            </p>
          )}
      </div>
    </div>
  );
}

/** How many of the tallest bars are picked out. */
const HIGHLIGHTED = 3;
/** Up to this many words, every bar carries its figure; past it, only the
 *  highlighted ones do and the rest show theirs on hover. */
const LABEL_ALL_UP_TO = 12;

/**
 * The prompt as a row of words, each under a bar for its influence.
 *
 * This was a row of chips whose red background got stronger with influence.
 * Shade is a poor carrier for size: on the default prompt the first and
 * second words differ by almost half and looked alike. A bar's height can be
 * compared at a glance, the words still read left to right as the sentence,
 * and the three that matter most are the only ones in colour.
 */
function ImportanceChart({
  entries,
  target,
}: {
  entries: GradientNorm[];
  target: string;
}) {
  const top = useMemo(() => {
    const ranked = entries
      .map((entry, index) => ({ ...entry, index }))
      .filter((entry) => entry.normalized > 0)
      .sort((a, b) => b.normalized - a.normalized)
      .slice(0, HIGHLIGHTED);
    return { ranked, indices: new Set(ranked.map((entry) => entry.index)) };
  }, [entries]);

  const labelAll = entries.length <= LABEL_ALL_UP_TO;

  return (
    <div>
      {top.ranked.length > 0 ? (
        <p className="mb-7 max-w-[66ch] font-serif text-[0.95rem] leading-relaxed text-slate-300">
          The chance of{" "}
          <span
            className="font-mono text-[0.9em] text-graphite"
            title={describeToken(target)}
          >
            {displayToken(target)}
          </span>{" "}
          coming next is most sensitive to{" "}
          {listWithAnd(top.ranked.map((entry) => nameToken(entry.token)))}.
          Nudging those words would move the prediction the most.
        </p>
      ) : null}

      <ol className="flex flex-wrap items-end gap-x-1 gap-y-4">
        {entries.map((entry, i) => {
          const highlighted = top.indices.has(i);
          const share = Math.max(0, Math.min(1, entry.normalized));
          return (
            <li
              key={i}
              className="group flex min-w-[2.25rem] flex-col items-center px-1"
              title={`${describeToken(entry.token)} · ${formatPercent(share)} of the tallest · gradient norm ${entry.norm.toFixed(4)}`}
            >
              {/* The figure rides on the tip of its bar, so a short bar's
                  number is not left hanging far above it. */}
              <span className="flex h-24 w-full flex-col items-center justify-end border-b border-rule sm:h-28">
                <span
                  className={
                    "mb-1 font-mono text-[0.65rem] leading-4 tabular-nums transition-opacity " +
                    (highlighted
                      ? "text-slate-200"
                      : labelAll
                        ? "text-slate-500"
                        : "text-slate-400 opacity-0 group-hover:opacity-100")
                  }
                >
                  {formatPercent(share)}
                </span>
                <span
                  className={
                    "block w-4 flex-shrink-0 rounded-t-[4px] " +
                    (highlighted ? "bg-vermillion" : "bg-slate-600")
                  }
                  style={{
                    height: `max(2px, calc((100% - 1.25rem) * ${share.toFixed(4)}))`,
                  }}
                />
              </span>
              <span
                className={
                  "mt-2 whitespace-nowrap text-sm " +
                  (isMarkerToken(entry.token)
                    ? "font-serif italic text-slate-500"
                    : highlighted
                      ? "font-mono text-graphite"
                      : "font-mono text-slate-400")
                }
              >
                {displayToken(entry.token)}
              </span>
            </li>
          );
        })}
      </ol>

      <p className="mt-6 flex flex-wrap items-center gap-x-6 gap-y-1 border-t border-rule pt-4 font-serif text-xs italic text-slate-500">
        <span className="inline-flex items-center gap-2">
          <span className="h-3 w-2 rounded-t-[3px] bg-vermillion" aria-hidden />
          the {top.ranked.length === 1 ? "word" : `${top.ranked.length} words`}{" "}
          that pull hardest
        </span>
        <span className="inline-flex items-center gap-2">
          <span className="h-3 w-2 rounded-t-[3px] bg-slate-600" aria-hidden />
          the rest
        </span>
        <span>
          height is relative to the tallest bar
          {labelAll ? "" : "; hover a word for its figure"}
        </span>
        <span className="not-italic font-mono text-[0.65rem] text-slate-600">
          ‖∂ log p(target) / ∂ embedding‖₂ per position
        </span>
      </p>
    </div>
  );
}
