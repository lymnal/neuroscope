import { describe, expect, it } from "vitest";
import {
  answerTrajectory,
  describeToken,
  displayToken,
  formatPercent,
  headFocus,
  headLabel,
  headPatternLabel,
  isMarkerToken,
  layerLabel,
  lensStory,
  listWithAnd,
  nameToken,
  settlesAt,
  splitAtDivergence,
  topAttended,
} from "@/lib/viz";

describe("displayToken", () => {
  it("drops the leading space, decoded or raw BPE", () => {
    expect(displayToken(" Paris")).toBe("Paris");
    expect(displayToken("ĠParis")).toBe("Paris");
    expect(displayToken("Paris")).toBe("Paris");
  });

  it("keeps a space inside a token", () => {
    expect(displayToken(" New York")).toBe("New York");
  });

  it("names the start-of-text marker", () => {
    expect(displayToken("<|endoftext|>")).toBe("start");
    expect(isMarkerToken("<|endoftext|>")).toBe(true);
    expect(isMarkerToken(" start")).toBe(false);
  });

  it("makes whitespace-only tokens visible", () => {
    expect(displayToken(" ")).toBe("␣");
    expect(displayToken("  ")).toBe("␣");
    expect(displayToken("\n")).toBe("⏎");
    expect(displayToken("Ċ")).toBe("⏎");
  });
});

describe("describeToken", () => {
  it("quotes the exact token so a leading space shows", () => {
    expect(describeToken(" Paris")).toBe("“ Paris”");
    expect(describeToken("ĠParis")).toBe("“ Paris”");
    expect(describeToken("<|endoftext|>")).toBe("start of text");
  });
});

describe("formatPercent", () => {
  it("rounds to a whole percentage", () => {
    expect(formatPercent(0.4137)).toBe("41%");
    expect(formatPercent(1)).toBe("100%");
    expect(formatPercent(0)).toBe("0%");
  });

  it("does not round a small non-zero value down to nothing", () => {
    expect(formatPercent(0.004)).toBe("<1%");
  });

  it("does not print NaN", () => {
    expect(formatPercent(Number.NaN)).toBe("n/a");
  });
});

describe("topAttended", () => {
  const row = [0.5, 0.1, 0.3, 0.06, 0.04];

  it("lists the strongest positions first", () => {
    expect(topAttended(row, 4).map((a) => a.index)).toEqual([0, 2, 1]);
  });

  it("ignores positions after the query token", () => {
    // Position 2 is the second strongest, but the token at position 1 cannot
    // see it.
    expect(topAttended(row, 1).map((a) => a.index)).toEqual([0, 1]);
  });

  it("drops weights at or below the floor", () => {
    expect(topAttended(row, 4, 5).map((a) => a.index)).toEqual([0, 2, 1, 3]);
    expect(topAttended([0.05, 0.05], 1)).toEqual([]);
  });
});

describe("splitAtDivergence", () => {
  it("splits at the first differing word", () => {
    const d = splitAtDivergence(
      "The tower is in Paris, France",
      "The tower is in ruins today",
    );
    expect(d.shared).toBe("The tower is in");
    expect(d.first).toBe(" Paris, France");
    expect(d.second).toBe(" ruins today");
  });

  it("never splits inside a word", () => {
    const d = splitAtDivergence("located in Paris", "located in Parma");
    expect(d.shared).toBe("located in");
    expect(d.first).toBe(" Paris");
    expect(d.second).toBe(" Parma");
  });

  it("returns everything as shared when the texts are identical", () => {
    const d = splitAtDivergence("same text", "same text");
    expect(d).toEqual({ shared: "same text", first: "", second: "" });
  });

  it("returns nothing shared when the first words differ", () => {
    const d = splitAtDivergence("Paris is", "Rome is");
    expect(d.shared).toBe("");
    expect(d.first).toBe("Paris is");
    expect(d.second).toBe("Rome is");
  });

  it("puts the rest of the longer text on its own side", () => {
    const d = splitAtDivergence("a b", "a b c");
    expect(d).toEqual({ shared: "a b", first: "", second: " c" });
  });
});

describe("answerTrajectory and settlesAt", () => {
  const layers = [
    { top_k: [{ token: " the", prob: 0.2 }, { token: " a", prob: 0.1 }] },
    { top_k: [{ token: " Paris", prob: 0.3 }, { token: " the", prob: 0.2 }] },
    { top_k: [{ token: " the", prob: 0.3 }, { token: " Paris", prob: 0.25 }] },
    { top_k: [{ token: " Paris", prob: 0.6 }, { token: " the", prob: 0.1 }] },
    { top_k: [{ token: " Paris", prob: 0.9 }, { token: " France", prob: 0.05 }] },
  ];

  it("reports a missing answer as unknown, not zero", () => {
    const steps = answerTrajectory(layers, " Paris");
    expect(steps[0]).toEqual({ prob: null, rank: null });
    expect(steps[2]).toEqual({ prob: 0.25, rank: 2 });
    expect(steps[4]).toEqual({ prob: 0.9, rank: 1 });
  });

  it("finds where the answer takes the lead for good", () => {
    // It led at layer 1 too, but lost the lead at layer 2.
    expect(settlesAt(answerTrajectory(layers, " Paris"))).toBe(3);
  });

  it("returns -1 when the answer is not the final top guess", () => {
    expect(settlesAt(answerTrajectory(layers, " the"))).toBe(-1);
    expect(settlesAt([])).toBe(-1);
  });
});

describe("listWithAnd", () => {
  it("joins the way a sentence would", () => {
    expect(listWithAnd([])).toBe("");
    expect(listWithAnd(["L00"])).toBe("L00");
    expect(listWithAnd(["L00", "L03"])).toBe("L00 and L03");
    expect(listWithAnd(["L00", "L03", "L05"])).toBe("L00, L03 and L05");
  });
});

describe("lensStory", () => {
  const guess = (token: string, prob: number) => ({ token, prob });

  it("separates leading early from leading for good", () => {
    // The shape of the default prompt on GPT-2: the answer leads early, is
    // overtaken by a guess the model is surer of, and returns at the end.
    const layers = [
      { top_k: [guess(" the", 0.59), guess(" order", 0.1)] },
      { top_k: [guess(" order", 0.55), guess(" the", 0.25)] },
      { top_k: [guess(" the", 0.33), guess(" order", 0.26)] },
      { top_k: [guess(" downtown", 0.71), guess(" southwest", 0.06)] },
      { top_k: [guess(" the", 0.28), guess(" a", 0.05)] },
    ];
    const story = lensStory(layers, " the");
    expect(story.settled).toBe(4);
    expect(story.ledEarlier).toEqual([0, 2]);
    expect(story.firstListed).toBe(0);
    expect(story.rival).toEqual({ token: " downtown", prob: 0.71, layer: 3 });
  });

  it("reports no rival when the answer ends up the surest guess", () => {
    const layers = [
      { top_k: [guess(" a", 0.2), guess(" Paris", 0.1)] },
      { top_k: [guess(" Paris", 0.6)] },
      { top_k: [guess(" Paris", 0.9)] },
    ];
    const story = lensStory(layers, " Paris");
    expect(story.settled).toBe(1);
    expect(story.ledEarlier).toEqual([]);
    expect(story.firstListed).toBe(0);
    expect(story.rival).toBeNull();
  });

  it("says when a layer does not list the answer at all", () => {
    const layers = [
      { top_k: [guess(" a", 0.2)] },
      { top_k: [guess(" Paris", 0.6)] },
    ];
    expect(lensStory(layers, " Paris").firstListed).toBe(1);
    expect(lensStory(layers, " Rome").firstListed).toBe(-1);
    expect(lensStory(layers, " Rome").settled).toBe(-1);
  });
  it("does not count the embedding row as something the model was surer of", () => {
    const layers = [
      { top_k: [{ token: "destro", prob: 0.74 }] },
      { top_k: [{ token: " John", prob: 0.3 }] },
      { top_k: [{ token: " Mary", prob: 0.68 }] },
    ];
    expect(lensStory(layers, " Mary").rival).toMatchObject({ token: "destro" });
    expect(lensStory(layers, " Mary", 1).rival).toBeNull();
  });

});

describe("headFocus", () => {
  it("measures a previous-token head as one", () => {
    const pattern = [
      [1, 0, 0],
      [1, 0, 0],
      [0, 1, 0],
    ];
    // Row 1's previous token is also the first token.
    expect(headFocus(pattern)).toEqual({ previous: 1, first: 0.5, self: 0 });
  });

  it("leaves the first position out of the averages", () => {
    // Every head has pattern[0][0] === 1. Counting it would give a head that
    // never looks at the start 33% "first" on a three-token prompt.
    const pattern = [
      [1, 0, 0],
      [0, 1, 0],
      [0, 0, 1],
    ];
    expect(headFocus(pattern)).toEqual({ previous: 0, first: 0, self: 1 });
  });

  it("has nothing to say about a single token", () => {
    expect(headFocus([[1]])).toEqual({ previous: 0, first: 0, self: 0 });
    expect(headFocus([])).toEqual({ previous: 0, first: 0, self: 0 });
  });
});

describe("labels", () => {
  it("names layers, heads and tokens the same way everywhere", () => {
    expect(layerLabel(4)).toBe("L04");
    expect(headLabel(4, 11)).toBe("L04 · H11");
    expect(nameToken(" Tower")).toBe("“Tower”");
    expect(nameToken("<|endoftext|>")).toBe("the start marker");
  });

  it("calls attention on position 0 by what position 0 is", () => {
    expect(headPatternLabel("first_token", true)).toBe("rests on the start marker");
    expect(headPatternLabel("first_token", false)).toBe("looks at the first word");
    expect(headPatternLabel("previous_token", true)).toBe("follows the previous word");
    expect(headPatternLabel("something new", true)).toBe("no single pattern");
  });
});
