import { Fragment, useEffect, useMemo, useState } from "react";
import { useAnalysisStore } from "@/store/analysisStore";
import { analysisOrigin } from "@/lib/api";
import { headMatrix } from "@/lib/tensorBridge";
import {
  describeToken,
  displayToken,
  formatPercent,
  headLabel,
  headPatternLabel,
  isMarkerToken,
  listWithAnd,
  nameToken,
  topAttended,
} from "@/lib/viz";

interface AttentionHeatmapProps {
  prompt: string;
}

/** #4b93cf, the same blue the head map uses for a head with a job. */
const BLUE = "75, 147, 207";
/** Weight below which a cell is drawn at this floor, so the grid stays visible. */
const FLOOR = 0.06;
/** Above this weight the blue is light enough that dark text reads better. */
const DARK_TEXT_FROM = 0.75;
/** Cells this strong or stronger carry their percentage. */
const LABEL_FROM = 0.2;

function shade(weight: number): string {
  return `rgba(${BLUE}, ${Math.max(FLOOR, Math.min(1, weight))})`;
}

function inkFor(weight: number): string {
  return weight >= DARK_TEXT_FROM ? "#0d0e14" : "#e9eaf0";
}

export default function AttentionHeatmap({ prompt }: AttentionHeatmapProps) {
  const attentions = useAnalysisStore((s) => s.attentions);
  const tokens = useAnalysisStore((s) => s.tokens);
  const headGrid = useAnalysisStore((s) => s.headGrid);
  const singleHead = useAnalysisStore((s) => s.singleHead);
  const selectedLayer = useAnalysisStore((s) => s.selectedLayer);
  const selectedHead = useAnalysisStore((s) => s.selectedHead);
  const setSelectedLayer = useAnalysisStore((s) => s.setSelectedLayer);
  const setSelectedHead = useAnalysisStore((s) => s.setSelectedHead);
  const attentionSource = useAnalysisStore((s) => s.attentionSource);
  const backendAllHeads = useAnalysisStore((s) => s.backendAllHeads);
  const backendStatus = useAnalysisStore((s) => s.backendStatus);
  const readAttentionHead = useAnalysisStore((s) => s.readAttentionHead);

  // The row the sentence view and the readout describe. Null follows the last
  // token, which is the one the model is predicting from.
  const [pinned, setPinned] = useState<number | null>(null);
  const [hover, setHover] = useState<{ i: number; j: number } | null>(null);
  const [isLoading, setIsLoading] = useState(false);

  useEffect(() => {
    setPinned(null);
    setHover(null);
  }, [tokens]);

  const matrix = useMemo(() => {
    const layerTensor = attentions?.get(selectedLayer);
    if (layerTensor) return headMatrix(layerTensor, selectedHead);
    if (
      singleHead &&
      singleHead.layer === selectedLayer &&
      singleHead.head === selectedHead
    ) {
      return singleHead.pattern;
    }
    return null;
  }, [attentions, singleHead, selectedLayer, selectedHead]);

  const firstLayer = attentions?.values().next().value;
  const numLayers = attentions && attentions.size > 0 ? attentions.size : 12;
  const numHeads = firstLayer ? firstLayer.shape[0] : 12;

  const backendOk = backendStatus === "connected";
  // A backend deployed before the all-heads route answers one head at a time.
  const oneAtATime = backendAllHeads === false && attentionSource !== "browser";
  const hasStart = tokens.length > 0 && isMarkerToken(tokens[0]);
  const cell = headGrid?.[selectedLayer]?.[selectedHead] ?? null;

  const handleReadHead = async () => {
    setIsLoading(true);
    try {
      await readAttentionHead(prompt, selectedLayer, selectedHead);
    } finally {
      setIsLoading(false);
    }
  };

  const n = matrix?.length ?? 0;
  const query = n > 0 ? Math.min(pinned ?? n - 1, n - 1) : 0;
  const showNumbers = n <= 16;

  return (
    <div className="relative overflow-hidden border border-rule bg-paper">
      <div className="atmosphere" />
      <div className="relative p-6 sm:p-10">
        <header className="mb-6 flex flex-wrap items-baseline justify-between gap-x-4 gap-y-2">
          <div className="min-w-0 flex-1 basis-48">
            <h3 className="label-caps text-graphite">One Head</h3>
            <p className="mt-1 font-serif text-xs italic text-slate-500">
              {cell
                ? `${headLabel(selectedLayer, selectedHead)} · ${headPatternLabel(cell.pattern, hasStart)}`
                : "where each word looks, for a single head"}
            </p>
          </div>
          {oneAtATime ? (
            <button
              type="button"
              disabled={isLoading || !backendOk || !prompt.trim()}
              onClick={handleReadHead}
              className="group inline-flex items-center gap-2 font-display text-sm italic text-cerulean-light transition-colors hover:text-cerulean-light/90 disabled:cursor-not-allowed disabled:text-slate-500"
            >
              <span className="text-base leading-none" aria-hidden>
                ↪
              </span>
              <span className="border-b border-dotted border-cerulean/40 pb-px group-hover:border-cerulean-light group-disabled:border-slate-800">
                {isLoading ? "reading…" : "read this head"}
              </span>
            </button>
          ) : null}
        </header>

        <div className="mb-7 flex flex-wrap gap-x-6 gap-y-3">
          <Selector
            label="layer"
            value={Math.min(selectedLayer, numLayers - 1)}
            onChange={setSelectedLayer}
            max={numLayers - 1}
          />
          <Selector
            label="head"
            value={Math.min(selectedHead, numHeads - 1)}
            onChange={setSelectedHead}
            max={numHeads - 1}
          />
        </div>

        {isLoading ? (
          <p className="font-serif italic text-slate-500">
            ▍ reading {headLabel(selectedLayer, selectedHead)}…
          </p>
        ) : matrix === null || n === 0 ? (
          <p className="max-w-[58ch] font-serif text-sm leading-relaxed text-slate-400">
            {oneAtATime ? (
              <>
                {singleHead
                  ? `${headLabel(selectedLayer, selectedHead)} has not been read yet. `
                  : "Choose a layer and a head, then read it. "}
                Reading sends your prompt to <code>{analysisOrigin()}</code>.
              </>
            ) : (
              "Read attention in the Every Head panel, then pick a square to see that head here."
            )}
          </p>
        ) : (
          <>
            <SentenceView
              tokens={tokens}
              row={matrix[query]}
              query={query}
              onPick={setPinned}
            />

            <p
              aria-live="polite"
              className="mb-3 mt-5 min-h-[2.75rem] max-w-[60ch] font-serif text-sm leading-relaxed text-slate-300"
            >
              {hover
                ? describeCell(tokens, matrix, hover.i, hover.j)
                : describeRow(tokens, matrix[query], query)}
            </p>

            <div className="overflow-x-auto pb-1">
              <div
                className={
                  "inline-grid gap-[2px] " +
                  (n <= 14
                    ? "[--cell:clamp(20px,2.5vw,36px)]"
                    : "[--cell:22px]")
                }
                style={{
                  gridTemplateColumns: `auto repeat(${n}, var(--cell))`,
                  gridTemplateRows: `auto repeat(${n}, var(--cell))`,
                }}
                onMouseLeave={() => setHover(null)}
              >
                <div className="flex items-end justify-end pb-1 pr-3 font-serif text-[0.65rem] italic leading-tight text-slate-500">
                  looks at →
                </div>
                {tokens.map((token, j) => (
                  <div
                    key={`col-${j}`}
                    className={
                      "flex items-center justify-start pb-1 font-mono text-[0.65rem] transition-colors " +
                      (hover?.j === j ? "text-graphite" : "text-slate-400")
                    }
                    style={{
                      writingMode: "vertical-rl",
                      transform: "rotate(180deg)",
                      maxHeight: "5rem",
                    }}
                    title={describeToken(token)}
                  >
                    <TokenText token={token} max="4rem" />
                  </div>
                ))}
                {matrix.map((row, i) => (
                  <Fragment key={`row-${i}`}>
                    <button
                      type="button"
                      aria-pressed={i === query}
                      onClick={() => setPinned(i)}
                      title={`${describeToken(tokens[i])} · show where it looks`}
                      className={
                        "flex items-center justify-end gap-1 whitespace-nowrap pr-3 font-mono text-[0.7rem] transition-colors hover:text-graphite focus:outline-none focus-visible:text-graphite " +
                        (i === query || hover?.i === i
                          ? "text-graphite"
                          : "text-slate-400")
                      }
                    >
                      <span
                        className={
                          "text-[0.6rem] text-cerulean-light " +
                          (i === query ? "" : "invisible")
                        }
                        aria-hidden
                      >
                        ▸
                      </span>
                      <TokenText token={tokens[i]} max="5rem" />
                    </button>
                    {row.map((weight, j) =>
                      j > i ? (
                        // A word cannot look at a later one. Left blank, so
                        // the half of the square that can never hold
                        // anything does not read as "looked, saw nothing".
                        <div key={`cell-${i}-${j}`} aria-hidden />
                      ) : (
                        <div
                          key={`cell-${i}-${j}`}
                          role="img"
                          aria-label={describeCell(tokens, matrix, i, j)}
                          onMouseEnter={() => setHover({ i, j })}
                          onClick={() => setPinned(i)}
                          className={
                            "flex cursor-pointer items-center justify-center rounded-[2px] font-mono text-[0.5rem] tabular-nums sm:text-[0.6rem] " +
                            (hover?.i === i && hover?.j === j
                              ? "outline outline-1 outline-offset-1 outline-graphite"
                              : "")
                          }
                          style={{
                            backgroundColor: shade(weight),
                            color: inkFor(weight),
                            boxShadow:
                              i === query
                                ? "inset 0 1px 0 rgba(233,234,240,0.4), inset 0 -1px 0 rgba(233,234,240,0.4)"
                                : undefined,
                          }}
                        >
                          {showNumbers && weight >= LABEL_FROM
                            ? Math.round(weight * 100)
                            : null}
                        </div>
                      ),
                    )}
                  </Fragment>
                ))}
              </div>
            </div>

            <div className="mt-6 flex flex-wrap items-center gap-x-6 gap-y-2 border-t border-rule pt-4 font-serif text-xs italic text-slate-500">
              <span className="inline-flex items-center gap-2">
                <span className="not-italic font-mono text-[0.65rem]">0%</span>
                <span
                  className="block h-2 w-24 rounded-[2px]"
                  style={{
                    background: `linear-gradient(to right, rgba(${BLUE}, ${FLOOR}), rgba(${BLUE}, 1))`,
                  }}
                  aria-hidden
                />
                <span className="not-italic font-mono text-[0.65rem]">
                  100%
                </span>
                <span>of that word&apos;s attention</span>
              </span>
              <span>
                each row is one word and adds up to 100%
                {showNumbers ? "; numbers are percentages" : ""}
              </span>
              <span>blank: a word cannot look at the ones after it</span>
            </div>
          </>
        )}
      </div>
    </div>
  );
}

/**
 * One row of the pattern laid over the sentence itself.
 *
 * The square below shows every word at once, which is the complete picture
 * and the harder one to read. This is the same head for a single word: the
 * sentence as written, each earlier word shaded by how much of that word's
 * attention it gets. Clicking another word moves the view to it.
 */
function SentenceView({
  tokens,
  row,
  query,
  onPick,
}: {
  tokens: string[];
  row: readonly number[];
  query: number;
  onPick: (index: number) => void;
}) {
  return (
    <div>
      <p className="mb-3 font-serif text-sm text-slate-400">
        Where {nameToken(tokens[query])} looks.{" "}
        <span className="italic text-slate-500">
          Click another word to look from there.
        </span>
      </p>
      <div className="flex flex-wrap items-start gap-x-1.5 gap-y-3">
        {tokens.map((token, j) => {
          const visible = j <= query;
          const weight = visible ? row[j] ?? 0 : 0;
          return (
            <button
              key={j}
              type="button"
              onClick={() => onPick(j)}
              aria-pressed={j === query}
              title={
                visible
                  ? `${describeToken(token)} · ${formatPercent(weight)}`
                  : `${describeToken(token)} · comes later, so it is not visible from here`
              }
              className="group flex flex-col items-center focus:outline-none"
            >
              <span
                className={
                  "rounded-[3px] px-1.5 py-1 font-mono text-sm leading-none transition-shadow group-hover:ring-1 group-hover:ring-slate-400 group-focus-visible:ring-1 group-focus-visible:ring-cerulean-light " +
                  (j === query ? "ring-1 ring-graphite " : "") +
                  (visible ? "" : "border border-dashed border-rule")
                }
                style={
                  visible
                    ? { backgroundColor: shade(weight), color: inkFor(weight) }
                    : { color: "#64748b" }
                }
              >
                <TokenText token={token} />
              </span>
              <span className="mt-1 h-3 font-mono text-[0.6rem] leading-none tabular-nums text-slate-400">
                {visible && weight >= 0.05 ? formatPercent(weight) : ""}
              </span>
            </button>
          );
        })}
      </div>
    </div>
  );
}

/** A token as a label: the start marker in italics, everything else as is. */
function TokenText({ token, max }: { token: string; max?: string }) {
  return (
    <span
      className={
        "truncate " + (isMarkerToken(token) ? "font-serif italic" : "")
      }
      style={max ? { maxWidth: max } : undefined}
    >
      {displayToken(token)}
    </span>
  );
}

function describeRow(
  tokens: string[],
  row: readonly number[],
  query: number,
): string {
  const who = nameToken(tokens[query]);
  if (query === 0) {
    return `${capitalize(who)} comes first, so it can only look at itself.`;
  }
  const top = topAttended(row, query);
  if (top.length === 0) {
    return `${capitalize(who)} spreads its attention thinly: nothing gets more than 5%.`;
  }
  const parts = top.map(
    (a) =>
      `${a.index === query ? "itself" : nameToken(tokens[a.index])} (${formatPercent(a.weight)})`,
  );
  return `${capitalize(who)} looks mostly at ${listWithAnd(parts)}.`;
}

function describeCell(
  tokens: string[],
  matrix: ReadonlyArray<readonly number[]>,
  i: number,
  j: number,
): string {
  const target = i === j ? "itself" : nameToken(tokens[j]);
  return `${capitalize(nameToken(tokens[i]))} gives ${formatPercent(matrix[i][j])} of its attention to ${target}.`;
}

function capitalize(text: string): string {
  return text.charAt(0).toUpperCase() + text.slice(1);
}

function Selector({
  label,
  value,
  onChange,
  max,
}: {
  label: string;
  value: number;
  onChange: (n: number) => void;
  max: number;
}) {
  return (
    <label className="inline-flex items-baseline gap-3">
      <span className="label-caps text-slate-500">{label}</span>
      <span className="relative">
        <select
          value={value}
          onChange={(e) => onChange(Number(e.target.value))}
          className="appearance-none border-b border-dotted border-rule bg-transparent px-1 pr-5 py-0.5 font-mono text-sm tabular-nums text-graphite focus:border-vermillion focus:outline-none"
        >
          {Array.from({ length: max + 1 }, (_, i) => (
            <option key={i} value={i} className="bg-paper text-graphite">
              {i}
            </option>
          ))}
        </select>
        <span
          className="pointer-events-none absolute right-0 top-1/2 -translate-y-1/2 text-xs text-slate-500"
          aria-hidden
        >
          ▾
        </span>
      </span>
    </label>
  );
}
