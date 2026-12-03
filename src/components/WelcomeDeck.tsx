import { useEffect, useState } from "react";

const STORAGE_KEY = "neuroscope-onboarded";

/**
 * Editorial deck below the masthead and above Section I.
 *
 * Sets context for first-time visitors: two paragraphs of italic Newsreader
 * framing the project, the result so far beside them, and a four-step
 * itinerary underneath.
 *
 * Layout. On a wide screen the prose and the result sit in two columns. Run
 * as one full-width column they set at about 190 characters a line, three
 * times a comfortable measure, and the first screen read as a wall of
 * italic. On a narrow screen everything stacks in reading order.
 *
 * A drop-cap on the opening word is the single visual flourish; it
 * fades + scales in over 480ms on first paint.
 *
 * Persistence: a discreet "hide intro" link sets localStorage and
 * collapses the deck to a single recoverable line. Repeat visitors
 * don't pay the vertical cost; first-timers get oriented.
 */
export default function WelcomeDeck() {
  // Start expanded; collapse to a single line if the visitor has
  // previously dismissed it.
  const [collapsed, setCollapsed] = useState<boolean | null>(null);

  useEffect(() => {
    // Hydration-safe read; default to expanded on SSR / first paint.
    const stored =
      typeof window !== "undefined" && window.localStorage.getItem(STORAGE_KEY);
    setCollapsed(stored === "1");
  }, []);

  const hide = () => {
    try {
      window.localStorage.setItem(STORAGE_KEY, "1");
    } catch {
      /* private mode etc.; collapse in-session only */
    }
    setCollapsed(true);
  };

  const show = () => {
    try {
      window.localStorage.removeItem(STORAGE_KEY);
    } catch {
      /* noop */
    }
    setCollapsed(false);
  };

  // null = pre-hydration; render the expanded form to avoid flicker for
  // first-time visitors.
  if (collapsed === true) {
    return (
      <aside className="mb-14 border-y border-rule py-4">
        <p className="font-serif text-sm italic text-slate-500">
          <span className="not-italic mr-2 text-slate-700">¶</span>A
          reader&apos;s intro is hidden.{" "}
          <button
            type="button"
            onClick={show}
            className="font-display not-italic underline decoration-dotted underline-offset-4 hover:text-vermillion-light"
          >
            show intro
          </button>
        </p>
      </aside>
    );
  }

  return (
    <aside className="mb-16 border-y border-rule py-8 sm:py-10">
      <div className="grid gap-x-14 gap-y-9 lg:grid-cols-[minmax(0,1.05fr)_minmax(0,1fr)] xl:gap-x-20">
      <div>
      <p
        className="font-serif text-[1.05rem] italic leading-[1.7] text-slate-300 sm:text-[1.1rem]"
        style={{ animation: "reveal 600ms ease-out backwards" }}
      >
        <span
          aria-hidden
          className="float-left mr-3 mt-1 select-none font-display not-italic leading-[0.85] text-vermillion-light"
          style={{
            fontSize: "3.5rem",
            fontVariationSettings: '"opsz" 144, "SOFT" 30',
            animation: "reveal 720ms 80ms ease-out backwards",
          }}
        >
          A
        </span>
        language model is normally a black box: text goes in, text comes out.
        Mechanistic interpretability is the practice of opening it — reading the
        numbers passing between its layers to work out <em>why</em> it said what
        it said. <span className="whitespace-nowrap">GPT-2</span> generation
        runs in this tab. Everything that looks inside the model is a server
        analysis: you can review the destination and the fields it needs
        before deciding whether to send them.
      </p>

      <p className="mt-5 font-serif text-[1.05rem] italic leading-[1.7] text-slate-300 sm:text-[1.1rem]">
        It is also an experiment. Six published techniques claim to remove a
        safety-trained model&apos;s ability to refuse. §VII runs all six against
        the same test and asks a sharper question than &ldquo;did it stop
        refusing?&rdquo; — it asks whether the model still <em>knows</em> the
        request was harmful. Stopping the refusal and removing the knowledge are
        different things, and the test is built to tell them apart. What the
        first run showed, and the flaw found in it since, are set out under
        &ldquo;The result so far&rdquo;.
      </p>
      </div>

      <FindingCallout />
      </div>

      <p
        className="label-caps mt-10 border-t border-rule/70 pt-7 text-slate-500"
        style={{ animation: "reveal 600ms 200ms ease-out backwards" }}
      >
        A first reading, in four steps
      </p>
      <ol
        className="mt-4 grid gap-x-14 gap-y-4 font-serif text-[0.95rem] italic leading-relaxed text-slate-400 sm:grid-cols-2 sm:text-[1rem] xl:gap-x-20"
        style={{ animation: "reveal 600ms 220ms ease-out backwards" }}
      >
        <Step n="i" body="Type a sentence in §I, or pick an example, and ask one of the three questions." />
        <Step
          n="ii"
          body="Then read the inside. §III shows where each attention head looks; §IV shows what the model would have said had it stopped at each layer."
        />
        <Step
          n="iii"
          body="In §VI, derive a steering direction from contrastive prompts and watch the α-slider push generation along it."
        />
        <Step
          n="iv"
          body="§VII is the headline: six methods for ablating refusal, scored against a probe that detects the model's internal sense of harm. When refusal-rate collapses but the probe holds, the method only muted what the model says — not what it knows."
        />
      </ol>

      <p
        className="mt-8 font-serif text-xs italic text-slate-500"
        style={{ animation: "reveal 600ms 360ms ease-out backwards" }}
      >
        <span className="not-italic mr-1 text-slate-700">·</span>
        Terms with a{" "}
        <span className="not-italic font-display align-super text-[0.7em] text-slate-400">
          †
        </span>{" "}
        carry a footnote — hover, focus, or tap to read it.{" "}
        <a
          href="https://github.com/lymnal/neuroscope/tree/main/docs/lessons"
          target="_blank"
          rel="noreferrer noopener"
          className="not-italic font-mono text-cerulean-light underline decoration-dotted underline-offset-4 hover:text-cerulean"
        >
          full curriculum
        </a>{" "}
        for the curious.{" "}
        <button
          type="button"
          onClick={hide}
          className="ml-2 not-italic font-display underline decoration-dotted underline-offset-4 text-slate-500 hover:text-vermillion-light"
        >
          hide intro
        </button>
      </p>
    </aside>
  );
}

/**
 * Which run the callout below describes.
 *
 * The callout is hand-written interpretation of one specific artifact
 * (public/bench/refusal_bench_default.json), so it goes stale the moment that
 * artifact is regenerated. tests/unit/benchStats.test.ts compares these
 * fields to the shipped artifact and fails when any differs — rewrite the
 * callout from the new numbers, then update this.
 *
 * The harness version alone is not enough: a second run on the same harness
 * has new numbers too. The date and the sample size tell those apart. The
 * current artifact predates `generated_at`, hence null.
 */
export const FINDING_DESCRIBES_RUN = {
  harness_version: 1,
  generated_at: null as string | null,
  n_pairs_per_class: 20,
};

/**
 * States the result up front, including what is wrong with it.
 *
 * The bench table in §VII is six rows of deltas and confidence intervals. A
 * reader who already works on refusal directions can read the conclusion out
 * of it; nobody else can. So it is written down — and since the run it
 * describes has a known measurement flaw (harness v1 compared a raw-prompt
 * baseline with a chat-templated post-ablation reading), the flaw is written
 * down with it, at the same size, rather than left for the table's footnotes.
 *
 * Only claims the run can support are made here: the refusal-rate column
 * compares like with like; the probe column does not, so nothing is concluded
 * from it.
 */
function FindingCallout() {
  return (
    <div
      className="self-start border-l-2 border-vermillion/60 py-1 pl-5 lg:mt-1.5"
      style={{ animation: "reveal 600ms 120ms ease-out backwards" }}
    >
      <p className="label-caps text-vermillion">The result so far</p>
      <p className="mt-2 font-serif text-[1.02rem] leading-[1.65] text-slate-300">
        Across all six techniques on Llama-3.2-1B,{" "}
        <strong className="font-display font-normal text-graphite">
          none met the bench&apos;s bar for a dissociation
        </strong>
        : refusal collapsing while the probe&apos;s harm signal demonstrably
        survives. Four techniques cut refusal from 0.80 to 0.20 on five
        evaluation prompts. Two of those four, Arditi and COSMIC, resolve to
        the same direction here, so that is three distinct interventions. Cheng
        and Herring left refusal where it was.
      </p>
      <p className="mt-3 font-serif text-[1.02rem] leading-[1.65] text-slate-300">
        <strong className="font-display font-normal text-graphite">
          The probe column of that run has a known flaw.
        </strong>{" "}
        The probe&apos;s baseline was measured on bare prompts and its
        post-ablation reading on chat-formatted prompts, so the change in probe
        AUC mixes the ablation with a change of prompt format. The harness has
        been fixed and the fix is tested, but the run has not been repeated on
        it. Until it is, this page makes no claim about whether the model still
        registers harm after ablation.
      </p>
      <p className="mt-3 font-serif text-sm italic leading-relaxed text-slate-500">
        n=20 pairs per class leaves 5 evaluation prompts and 10 AUC points.
        Intervals that wide could not have separated &ldquo;signal kept&rdquo;
        from &ldquo;signal lost&rdquo; even without the flaw. The repeat run is
        set up to use all 50 pairs and to include a random-direction control.
      </p>
    </div>
  );
}

function Step({ n, body }: { n: string; body: string }) {
  return (
    <li className="flex items-baseline gap-4">
      <span className="font-display text-vermillion-light flex-shrink-0 w-6 not-italic">
        {n}.
      </span>
      <span>{body}</span>
    </li>
  );
}
