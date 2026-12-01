import { Fragment, useMemo, useState, type ReactNode } from "react";
import { useAnalysisStore } from "@/store/analysisStore";
import type { HeadGridCell } from "@/store/analysisStore";
import { analysisOrigin } from "@/lib/api";
import { headMatrix } from "@/lib/tensorBridge";
import {
  formatPercent,
  headFocus,
  headLabel,
  headPatternLabel,
  isMarkerToken,
  layerLabel,
} from "@/lib/viz";
import BackendLine from "./BackendLine";

type Pattern = HeadGridCell["pattern"];

interface HeadGridProps {
  prompt: string;
}

/** Legend order: the heads worth opening first, then the quiet ones. */
const LEGEND_ORDER: Pattern[] = [
  "induction",
  "previous_token",
  "broadcasting",
  "other",
  "first_token",
];

/**
 * The mark for one head.
 *
 * On real GPT-2 attention about 120 of the 144 heads rest on the start
 * marker, so a grid with one saturated colour per class was a wall of a
 * single colour with the interesting heads lost in it. Here the two classes
 * with a specific job carry the colour (and a glyph, so they do not depend on
 * it), and the rest are neutral: a dim square, a hollow one, a dot.
 *
 * #4b93cf and the vermillion were checked together against the panel
 * background with the dataviz palette validator (colour-blind separation
 * and contrast both pass).
 */
function HeadMark({ pattern }: { pattern: Pattern }) {
  switch (pattern) {
    case "induction":
      return (
        <span className="flex h-full w-full items-center justify-center rounded-[3px] bg-vermillion">
          <span className="select-none text-[0.62rem] leading-none text-white">
            ★
          </span>
        </span>
      );
    case "previous_token":
      return (
        <span className="flex h-full w-full items-center justify-center rounded-[3px] bg-[#4b93cf]">
          <svg
            viewBox="0 0 10 10"
            className="h-[45%] w-[45%]"
            fill="none"
            stroke="#0d0e14"
            strokeWidth="1.6"
            strokeLinecap="round"
            strokeLinejoin="round"
            aria-hidden
          >
            <path d="M8.5 5H1.5M4.5 2L1.5 5l3 3" />
          </svg>
        </span>
      );
    case "broadcasting":
      return (
        <span className="block h-full w-full rounded-[3px] border border-slate-500" />
      );
    case "first_token":
      return <span className="block h-full w-full rounded-[3px] bg-slate-700/55" />;
    default:
      return (
        <span className="flex h-full w-full items-center justify-center rounded-[3px] border border-rule">
          <span className="h-1 w-1 rounded-full bg-slate-500" />
        </span>
      );
  }
}

export default function HeadGrid({ prompt }: HeadGridProps) {
  const headGrid = useAnalysisStore((s) => s.headGrid);
  const attentions = useAnalysisStore((s) => s.attentions);
  const tokens = useAnalysisStore((s) => s.tokens);
  const selectedLayer = useAnalysisStore((s) => s.selectedLayer);
  const selectedHead = useAnalysisStore((s) => s.selectedHead);
  const setSelectedLayer = useAnalysisStore((s) => s.setSelectedLayer);
  const setSelectedHead = useAnalysisStore((s) => s.setSelectedHead);
  const attentionSource = useAnalysisStore((s) => s.attentionSource);
  const attentionPrompt = useAnalysisStore((s) => s.attentionPrompt);
  const backendAllHeads = useAnalysisStore((s) => s.backendAllHeads);
  const backendStatus = useAnalysisStore((s) => s.backendStatus);
  const backendError = useAnalysisStore((s) => s.backendError);
  const readAttention = useAnalysisStore((s) => s.readAttention);

  const [isLoading, setIsLoading] = useState(false);
  const [hovered, setHovered] = useState<HeadGridCell | null>(null);

  const backendOk = backendStatus === "connected";
  const hasStart = tokens.length > 0 && isMarkerToken(tokens[0]);
  const canReadAll = backendAllHeads === true;
  const stale =
    headGrid !== null && attentionPrompt !== null && attentionPrompt !== prompt;

  const handleRead = async () => {
    setIsLoading(true);
    try {
      await readAttention(prompt);
    } finally {
      setIsLoading(false);
    }
  };

  const counts = useMemo(() => {
    const tally: Record<Pattern, number> = {
      induction: 0,
      previous_token: 0,
      broadcasting: 0,
      first_token: 0,
      other: 0,
    };
    for (const row of headGrid ?? []) for (const cell of row) tally[cell.pattern]++;
    return tally;
  }, [headGrid]);

  const selectedCell = headGrid?.[selectedLayer]?.[selectedHead] ?? null;
  const shown = hovered ?? selectedCell;
  const shownFocus = useMemo(() => {
    if (!shown || !attentions) return null;
    const layerTensor = attentions.get(shown.layer);
    return layerTensor ? headFocus(headMatrix(layerTensor, shown.head)) : null;
  }, [shown, attentions]);

  const numLayers = headGrid?.length ?? 0;
  const numHeads = headGrid?.[0]?.length ?? 0;
  const total = numLayers * numHeads;

  return (
    <div className="relative overflow-hidden border border-rule bg-paper">
      <div className="atmosphere" />
      <div className="relative p-6 sm:p-10">
        <header className="mb-6 flex flex-wrap items-baseline justify-between gap-x-4 gap-y-2">
          <div className="min-w-0 flex-1 basis-48">
            <h3 className="label-caps text-graphite">Every Head</h3>
            <p className="mt-1 font-serif text-xs italic text-slate-500">
              one square per head, marked by what it mostly looks at
            </p>
          </div>
          {attentionSource !== "browser" && canReadAll ? (
            <button
              type="button"
              disabled={isLoading || !backendOk || !prompt.trim()}
              onClick={handleRead}
              className="group inline-flex items-center gap-2 font-display text-sm italic text-cerulean-light transition-colors hover:text-cerulean-light/90 disabled:cursor-not-allowed disabled:text-slate-500"
            >
              <span className="text-base leading-none" aria-hidden>
                ↪
              </span>
              <span className="border-b border-dotted border-cerulean/40 pb-px group-hover:border-cerulean-light group-disabled:border-slate-800">
                {isLoading
                  ? "reading…"
                  : headGrid
                    ? "read attention again"
                    : "read attention"}
              </span>
            </button>
          ) : null}
        </header>

        <BackendLine ok={backendOk} error={backendError} />

        {isLoading ? (
          <p className="font-serif italic text-slate-500">
            ▍ reading every head in one pass…
          </p>
        ) : headGrid === null ? (
          <EmptyState
            backendOk={backendOk}
            backendAllHeads={backendAllHeads}
            selectedLayer={selectedLayer}
            selectedHead={selectedHead}
            onPick={(l, h) => {
              setSelectedLayer(l);
              setSelectedHead(h);
            }}
          />
        ) : (
          <>
            {stale ? (
              <p className="mb-5 border-l-2 border-slate-600 pl-3 font-serif text-sm italic text-slate-400">
                This was read for an earlier prompt. Read attention again to
                see the one in the box above.
              </p>
            ) : null}

            <p className="mb-7 max-w-[62ch] font-serif text-[0.95rem] leading-relaxed text-slate-300">
              {total} heads, one square each.{" "}
              {counts.first_token > 0
                ? hasStart
                  ? `For this prompt ${counts.first_token} of them mostly rest on the start marker, which is commonly read as a head having nothing to pick out here. `
                  : `For this prompt ${counts.first_token} of them mostly look at the first word. `
                : ""}
              {counts.induction > 0 || counts.previous_token > 0
                ? `Open the marked ones first: ${[
                    counts.induction > 0
                      ? `${counts.induction} induction head${counts.induction === 1 ? "" : "s"} (★)`
                      : null,
                    counts.previous_token > 0
                      ? `${counts.previous_token} that follow${counts.previous_token === 1 ? "s" : ""} the previous word (←)`
                      : null,
                  ]
                    .filter(Boolean)
                    .join(" and ")}.`
                : "None follows the previous word or completes a repeat on this prompt."}
            </p>

            <GridFrame
              numLayers={numLayers}
              numHeads={numHeads}
              onLeave={() => setHovered(null)}
            >
              {(l, h) => {
                const cell = headGrid[l][h];
                const isSelected = l === selectedLayer && h === selectedHead;
                return (
                  <button
                    type="button"
                    data-head={`${l}-${h}`}
                    data-pattern={cell.pattern}
                    aria-pressed={isSelected}
                    aria-label={`${headLabel(l, h)}: ${headPatternLabel(cell.pattern, hasStart)}`}
                    className={CELL_BUTTON + (isSelected ? CELL_SELECTED : "")}
                    onMouseEnter={() => setHovered(cell)}
                    onFocus={() => setHovered(cell)}
                    onBlur={() => setHovered(null)}
                    onClick={() => {
                      setSelectedLayer(l);
                      setSelectedHead(h);
                    }}
                  >
                    <HeadMark pattern={cell.pattern} />
                  </button>
                );
              }}
            </GridFrame>

            {/* What the hovered head does, or the selected one. Fixed height
                so the legend below does not jump as the pointer moves. */}
            <p
              aria-live="polite"
              className="mt-6 min-h-[4.5rem] max-w-[62ch] font-serif text-sm leading-relaxed text-slate-300"
            >
              {shown ? (
                <>
                  <span className="font-mono text-[0.85em] text-graphite">
                    {headLabel(shown.layer, shown.head)}
                  </span>
                  <span className="mx-2 text-slate-600">·</span>
                  <span className="label-caps text-slate-500">
                    {hovered ? "under the pointer" : "selected"}
                  </span>
                  <br />
                  {describeHead(shown, shownFocus, hasStart)}
                </>
              ) : null}
            </p>

            <ul className="mt-2 flex flex-wrap gap-x-6 gap-y-2 border-t border-rule pt-4">
              {LEGEND_ORDER.map((pattern) => (
                <li
                  key={pattern}
                  className={
                    "flex items-center gap-2 " +
                    (counts[pattern] === 0 ? "opacity-45" : "")
                  }
                >
                  <span className="block h-3.5 w-3.5 flex-shrink-0">
                    <HeadMark pattern={pattern} />
                  </span>
                  <span className="font-serif text-xs italic text-slate-400">
                    {headPatternLabel(pattern, hasStart)}
                  </span>
                  <span className="font-mono text-[0.7rem] tabular-nums text-slate-500">
                    {counts[pattern]}
                  </span>
                </li>
              ))}
            </ul>
          </>
        )}
      </div>
    </div>
  );
}

function describeHead(
  cell: HeadGridCell,
  focus: ReturnType<typeof headFocus> | null,
  hasStart: boolean,
): string {
  const first = hasStart ? "the start marker" : "the first word";
  switch (cell.pattern) {
    case "induction":
      return `Induction head (score ${cell.inductionScore.toFixed(2)}): where a word repeats, it looks at what came after that word the first time.`;
    case "previous_token":
      return focus
        ? `Follows the previous word: on average ${formatPercent(focus.previous)} of each word's attention goes to the word before it.`
        : "Follows the previous word.";
    case "first_token":
      return focus
        ? `${hasStart ? "Rests on the start marker" : "Looks at the first word"}: on average ${formatPercent(focus.first)} of each word's attention goes there.`
        : hasStart
          ? "Rests on the start marker."
          : "Looks at the first word.";
    case "broadcasting":
      return "Spreads its attention across the sentence; no single word gets most of it.";
    default:
      return focus
        ? `No single pattern: on average ${formatPercent(focus.previous)} on the previous word, ${formatPercent(focus.first)} on ${first} and ${formatPercent(focus.self)} on the word itself.`
        : "No single pattern stands out.";
  }
}

const CELL_BUTTON =
  "relative rounded-[3px] transition-[filter,box-shadow] hover:brightness-125 focus:outline-none focus-visible:ring-2 focus-visible:ring-cerulean-light ";
const CELL_SELECTED = "z-10 ring-2 ring-graphite ring-offset-2 ring-offset-paper";

/** Layers down the side, heads along the top, one cell for each pair. */
function GridFrame({
  numLayers,
  numHeads,
  onLeave,
  children,
}: {
  numLayers: number;
  numHeads: number;
  onLeave?: () => void;
  children: (layer: number, head: number) => ReactNode;
}) {
  return (
    <div className="overflow-x-auto pb-1">
      <div
        className="inline-grid gap-[2px] [--cell:clamp(16px,4.6vw,28px)]"
        style={{
          gridTemplateColumns: `auto repeat(${numHeads}, var(--cell))`,
          gridAutoRows: "var(--cell)",
        }}
        onMouseLeave={onLeave}
      >
        <div className="flex items-end justify-end pb-1 pr-2 font-serif text-[0.65rem] italic text-slate-500">
          head
        </div>
        {Array.from({ length: numHeads }, (_, h) => (
          <div
            key={`col-${h}`}
            className="flex items-end justify-center pb-1 font-mono text-[0.6rem] text-slate-500"
          >
            {h}
          </div>
        ))}
        {Array.from({ length: numLayers }, (_, l) => (
          <Fragment key={`row-${l}`}>
            <div className="flex items-center justify-end whitespace-nowrap pr-2 font-mono text-[0.65rem] text-slate-400">
              {layerLabel(l)}
            </div>
            {Array.from({ length: numHeads }, (_, h) => (
              <Fragment key={`cell-${l}-${h}`}>{children(l, h)}</Fragment>
            ))}
          </Fragment>
        ))}
      </div>
    </div>
  );
}

/** The size the one-head panel also assumes before anything has been read
 *  (GPT-2 small, the backend's default model). */
const UNREAD_LAYERS = 12;
const UNREAD_HEADS = 12;

function EmptyState({
  backendOk,
  backendAllHeads,
  selectedLayer,
  selectedHead,
  onPick,
}: {
  backendOk: boolean;
  backendAllHeads: boolean | null;
  selectedLayer: number;
  selectedHead: number;
  onPick: (layer: number, head: number) => void;
}) {
  if (!backendOk) return null; // BackendLine above has said why.
  if (backendAllHeads === false) {
    // An older backend answers one head per request, and each request asks
    // the visitor first, so the map cannot be filled in. It still works as
    // the way to choose a head: the same grid, empty, with nothing claimed
    // about any square.
    return (
      <>
        <p className="mb-7 max-w-[58ch] font-serif text-sm leading-relaxed text-slate-400">
          The connected backend answers for one head at a time, so the squares
          stay unmarked. Pick one here, then read it in the panel beside this
          one.
        </p>
        <GridFrame numLayers={UNREAD_LAYERS} numHeads={UNREAD_HEADS}>
          {(l, h) => {
            const isSelected = l === selectedLayer && h === selectedHead;
            return (
              <button
                type="button"
                data-pick={`${l}-${h}`}
                aria-pressed={isSelected}
                aria-label={`${headLabel(l, h)}: not read`}
                className={CELL_BUTTON + (isSelected ? CELL_SELECTED : "")}
                onClick={() => onPick(l, h)}
              >
                <span className="block h-full w-full rounded-[3px] border border-rule" />
              </button>
            );
          }}
        </GridFrame>
        <p className="mt-6 font-serif text-sm text-slate-300">
          <span className="font-mono text-[0.85em] text-graphite">
            {headLabel(selectedLayer, selectedHead)}
          </span>
          <span className="mx-2 text-slate-600">·</span>
          <span className="label-caps text-slate-500">selected</span>
        </p>
      </>
    );
  }
  return (
    <p className="max-w-[58ch] font-serif text-sm leading-relaxed text-slate-400">
      Attention is read from the analysis backend. The model running in this
      tab reports its next-word scores and nothing else. Reading sends your
      prompt to <code>{analysisOrigin()}</code>.
    </p>
  );
}
