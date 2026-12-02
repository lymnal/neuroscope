import { splitAtDivergence } from "@/lib/viz";

/** Strip GPT-2's start marker if the backend echoed it. */
export function cleanGeneration(text: string): string {
  return text.replace(/^<\|endoftext\|>/, "").trimStart();
}

interface DivergedTextProps {
  /** The generation this column shows. */
  text: string;
  /** The generation beside it. Undefined while only one exists. */
  other: string | undefined;
  /** Colour of the mark where this text leaves the other. */
  accent: "slate" | "cerulean" | "vermillion";
}

const MARK: Record<DivergedTextProps["accent"], string> = {
  slate: "bg-slate-300",
  cerulean: "bg-cerulean-light",
  vermillion: "bg-vermillion-light",
};

/**
 * One of two generations, with the part it shares with the other dimmed.
 *
 * A baseline and its steered or ablated twin start from the same prompt and
 * usually agree for a sentence before they part. Printed as two plain
 * blocks, finding where they part is the reader's job; here the shared
 * opening recedes, a mark stands where they part, and what follows is at
 * full strength.
 */
export default function DivergedText({ text, other, accent }: DivergedTextProps) {
  const mine = cleanGeneration(text);
  if (other === undefined) {
    return <span className="whitespace-pre-wrap">{mine}</span>;
  }
  const { shared, first } = splitAtDivergence(mine, cleanGeneration(other));
  return (
    <span className="whitespace-pre-wrap">
      <span className="text-slate-500">{shared}</span>
      {first !== "" ? (
        <span
          aria-hidden
          className={
            "mx-[0.35em] inline-block h-[1.05em] w-[2px] translate-y-[0.18em] rounded-full " +
            MARK[accent]
          }
        />
      ) : null}
      <span className="text-graphite">{first.replace(/^\s+/, "")}</span>
    </span>
  );
}

/** One line saying where two generations part, for under the pair. */
export function divergenceNote(a: string, b: string): string {
  const { shared, first, second } = splitAtDivergence(
    cleanGeneration(a),
    cleanGeneration(b),
  );
  if (first === "" && second === "") {
    return "The two texts are identical: this change did not alter what the model wrote.";
  }
  if (shared === "") return "The two texts differ from the first word.";
  const words = shared.trim().split(/\s+/);
  const tail = words.slice(-3).join(" ");
  return `Identical for the first ${words.length} word${words.length === 1 ? "" : "s"}, up to “${words.length > 3 ? "… " : ""}${tail}”. They part at the mark.`;
}
