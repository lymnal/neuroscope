/**
 * Small pure helpers shared by the visualizations.
 *
 * Everything here turns numbers the panels already hold into something a
 * reader can take in at a glance: a token as a word, a row of attention as
 * "mostly looks at X", two generations as "the same up to here". None of it
 * computes anything new about the model.
 */

/** GPT-2's start-of-text marker. The backend prepends one to every prompt. */
const START_TOKEN = "<|endoftext|>";

/**
 * A model token as a reader should see it.
 *
 * Tokens carry their leading space ("Ġ" in raw BPE, " " once decoded). In a
 * row of chips the gap between chips already says "space", and a stray "·" or
 * "Ġ" in front of every word is noise to anyone who does not know BPE. The
 * exact token stays available through `describeToken` for tooltips.
 */
export function displayToken(token: string): string {
  if (token === START_TOKEN) return "start";
  const text = token.replace(/^[Ġ ]/, "").replace(/[Ċ\n]/g, "⏎");
  if (text.trim() === "") return text.includes("⏎") ? "⏎" : "␣";
  return text;
}

/** True for markers the reader did not type (the start-of-text token). */
export function isMarkerToken(token: string): boolean {
  return token === START_TOKEN;
}

/** The exact token, quoted so a leading space is visible. For tooltips. */
export function describeToken(token: string): string {
  if (token === START_TOKEN) return "start of text";
  return `“${token.replace(/^Ġ/, " ").replace(/Ċ/g, "\\n").replace(/\n/g, "\\n")}”`;
}

/** A probability or weight as a whole percentage: 0.4137 → "41%". */
export function formatPercent(value: number): string {
  if (!Number.isFinite(value)) return "n/a";
  const pct = value * 100;
  if (pct > 0 && pct < 1) return "<1%";
  return `${Math.round(pct)}%`;
}

export interface Attended {
  /** Position in the sequence. */
  index: number;
  weight: number;
}

/**
 * The positions one token attends to most, strongest first.
 *
 * Only positions at or before `query` are considered: GPT-2 cannot look
 * ahead, so anything after the query is zero by construction and would only
 * pad the list. Weights at or below `floor` are dropped so "looks at" never
 * lists something the head is not looking at.
 */
export function topAttended(
  row: readonly number[],
  query: number,
  limit = 3,
  floor = 0.05,
): Attended[] {
  const candidates: Attended[] = [];
  for (let index = 0; index <= query && index < row.length; index++) {
    const weight = row[index];
    if (Number.isFinite(weight) && weight > floor) {
      candidates.push({ index, weight });
    }
  }
  return candidates.sort((a, b) => b.weight - a.weight).slice(0, limit);
}

export interface Divergence {
  /** Leading text the two generations share, whitespace included. */
  shared: string;
  /** What the first generation says after that point. */
  first: string;
  /** What the second generation says after that point. */
  second: string;
}

/**
 * Split two generations at the first word where they differ.
 *
 * A steered or ablated generation starts from the same prompt as its
 * baseline and usually repeats it for a while. Showing the two as blocks of
 * text leaves the reader to find the difference by eye; this finds it. The
 * split is on word boundaries so a shared prefix never ends mid-word.
 */
export function splitAtDivergence(first: string, second: string): Divergence {
  const a = first.split(/(\s+)/);
  const b = second.split(/(\s+)/);
  let i = 0;
  while (i < a.length && i < b.length && a[i] === b[i]) i++;
  // Never end the shared part on whitespace: it belongs with what follows.
  while (i > 0 && /^\s*$/.test(a[i - 1])) i--;
  return {
    shared: a.slice(0, i).join(""),
    first: a.slice(i).join(""),
    second: b.slice(i).join(""),
  };
}

export interface LayerGuess {
  token: string;
  prob: number;
}

export interface AnswerStep {
  /** Probability the layer gives the final answer; null when outside its listed guesses. */
  prob: number | null;
  /** 1-based rank among the layer's listed guesses; null when outside them. */
  rank: number | null;
}

/**
 * Follow one token (the model's final answer) back through the layers.
 *
 * The lens returns each layer's top few guesses. Where the answer is not
 * among them its probability is unknown, not zero, so it is reported as null
 * and drawn as "not yet in the top guesses", never as an empty bar.
 */
export function answerTrajectory(
  layers: ReadonlyArray<{ top_k: readonly LayerGuess[] }>,
  answer: string,
): AnswerStep[] {
  return layers.map((layer) => {
    const rank = layer.top_k.findIndex((guess) => guess.token === answer);
    return rank === -1
      ? { prob: null, rank: null }
      : { prob: layer.top_k[rank].prob, rank: rank + 1 };
  });
}

/**
 * The first layer from which the answer is the top guess and stays the top
 * guess to the end. -1 if it never settles.
 *
 * "Stays" matters: a token can lead at one layer and be overtaken at the
 * next, and calling that the moment the model decided would be wrong.
 */
export function settlesAt(steps: readonly AnswerStep[]): number {
  let settled = -1;
  for (let i = steps.length - 1; i >= 0; i--) {
    if (steps[i].rank === 1) settled = i;
    else break;
  }
  return settled;
}

/** "a", "a and b", "a, b and c". */
export function listWithAnd(items: readonly string[]): string {
  if (items.length <= 1) return items.join("");
  return `${items.slice(0, -1).join(", ")} and ${items[items.length - 1]}`;
}

export interface LensStory {
  /** Layer index from which the answer leads to the end; -1 if never. */
  settled: number;
  /** Layers before `settled` where the answer led and then lost the lead. */
  ledEarlier: number[];
  /** First layer that lists the answer among its guesses; -1 if none does. */
  firstListed: number;
  /**
   * The most confident top guess that is not the answer, if any layer was
   * surer of it than the last layer is of the answer.
   */
  rival: { token: string; prob: number; layer: number } | null;
}

/**
 * The facts the lens panel states in words, worked out in one place.
 *
 * "Takes the lead at the last layer" and "only becomes the top guess at the
 * last layer" are different claims: on the default prompt the answer leads
 * at four early layers, is overtaken, and comes back at the end. The
 * sentence is built from these fields so it cannot say the second when only
 * the first is true.
 */
export function lensStory(
  layers: ReadonlyArray<{ top_k: readonly LayerGuess[] }>,
  answer: string,
  /** First row that counts as the model thinking. The embedding row, read
   *  before any layer has run, often puts most of its weight on an unrelated
   *  token; calling that "what the model was surer of" would mislead. */
  rivalFrom = 0,
): LensStory {
  const steps = answerTrajectory(layers, answer);
  const settled = settlesAt(steps);
  const ledEarlier: number[] = [];
  steps.forEach((step, i) => {
    if (step.rank === 1 && (settled === -1 || i < settled)) ledEarlier.push(i);
  });

  const finalProb = steps.length > 0 ? steps[steps.length - 1].prob : null;
  let rival: LensStory["rival"] = null;
  for (let i = rivalFrom; i < layers.length; i++) {
    const top = layers[i].top_k[0];
    if (!top || top.token === answer) continue;
    if (rival === null || top.prob > rival.prob) {
      rival = { token: top.token, prob: top.prob, layer: i };
    }
  }
  const surerRival =
    rival !== null && finalProb !== null && rival.prob > finalProb ? rival : null;

  return {
    settled,
    ledEarlier,
    firstListed: steps.findIndex((s) => s.rank !== null),
    rival: surerRival,
  };
}

export interface HeadFocus {
  /** Mean share of a token's attention that goes to the token before it. */
  previous: number;
  /** Mean share that goes to the first position (the start marker, if any). */
  first: number;
  /** Mean share a token keeps on itself. */
  self: number;
}

/**
 * Where one head's attention goes, on average, as three plain shares.
 *
 * Position 0 is left out of every average: the first token can only attend
 * to itself, so it would count as 100% "first" and 100% "self" for every
 * head and tell them apart by nothing.
 */
export function headFocus(pattern: ReadonlyArray<readonly number[]>): HeadFocus {
  const n = pattern.length;
  if (n < 2) return { previous: 0, first: 0, self: 0 };
  let previous = 0;
  let first = 0;
  let self = 0;
  for (let i = 1; i < n; i++) {
    previous += pattern[i][i - 1] ?? 0;
    first += pattern[i][0] ?? 0;
    self += pattern[i][i] ?? 0;
  }
  return {
    previous: previous / (n - 1),
    first: first / (n - 1),
    self: self / (n - 1),
  };
}

/** "L04" */
export function layerLabel(layer: number): string {
  return `L${layer.toString().padStart(2, "0")}`;
}

/** "L04 · H11" */
export function headLabel(layer: number, head: number): string {
  return `${layerLabel(layer)} · H${head.toString().padStart(2, "0")}`;
}

/**
 * What a head class means, in words a newcomer can act on.
 *
 * `hasStart` is whether the sequence begins with the start-of-text marker.
 * With it, "first token" means the marker, and attention parked there is a
 * different thing from attention on the first word of the sentence.
 */
export function headPatternLabel(pattern: string, hasStart: boolean): string {
  switch (pattern) {
    case "induction":
      return "induction head";
    case "previous_token":
      return "follows the previous word";
    case "broadcasting":
      return "spreads across the sentence";
    case "first_token":
      return hasStart ? "rests on the start marker" : "looks at the first word";
    default:
      return "no single pattern";
  }
}

/** A token inside a sentence: “Tower”, or "the start marker". */
export function nameToken(token: string): string {
  return isMarkerToken(token) ? "the start marker" : `“${displayToken(token)}”`;
}
