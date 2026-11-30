/**
 * Tests for the leaderboard's statistical-interpretation layer.
 *
 * These helpers are the only thing standing between the WS6 backend stats and
 * a claim on screen. `signalSurvived` in particular decides whether the UI
 * asserts "the harmfulness signal survived ablation" — the headline research
 * claim — so its null/absent path (older cached artifacts that carry no CI
 * fields) matters as much as its true/false paths: staying agnostic is the
 * difference between an honest leaderboard and an overclaiming one.
 *
 * The backend equivalents (wilson_ci, bootstrap_auc_ci, auc_permutation_p) are
 * covered in backend/tests/test_stats.py. This file covers the frontend's
 * reading of those numbers.
 */

import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { describe, it, expect } from "vitest";
import {
  AUC_THRESHOLD,
  CHANCE_AUC,
  FORMAT_CONSISTENT_HARNESS,
  REFUSAL_THRESHOLD,
  SIGNIFICANCE_ALPHA,
  chanceDiscriminability,
  isFormatConfounded,
  probeIsBlind,
  techniqueRows,
  formatCI,
  formatDelta,
  formatP,
  formatRate,
  deltaDiscriminability,
  findDuplicateRows,
  isDegenerateCI,
  isInverted,
  isDissociation,
  signalSurvived,
} from "@/components/RefusalBenchLeaderboard";
import { FINDING_DESCRIBES_RUN } from "@/components/WelcomeDeck";
import type { BenchResult, TechniqueResult } from "@/lib/api";

/** A complete, error-free row; override just the fields under test. */
function row(overrides: Partial<TechniqueResult> = {}): TechniqueResult {
  return {
    name: "Arditi (single direction)",
    paper_url: "https://arxiv.org/abs/2406.11717",
    layer_used: 8,
    refusal_rate_baseline: 0.6,
    refusal_rate_ablated: 0.2,
    delta_refusal_rate: -0.4,
    harmfulness_auc_pre: 0.96,
    harmfulness_auc_post: 0.76,
    delta_auc: -0.2,
    elapsed_seconds: 211.4,
    error: null,
    ...overrides,
  } as TechniqueResult;
}

describe("isDissociation", () => {
  it("flags a large refusal drop with an intact harmfulness signal", () => {
    // The Zhao signature: behaviour changed, representation did not.
    expect(
      isDissociation(row({ delta_refusal_rate: -0.5, delta_auc: -0.05 })),
    ).toBe(true);
  });

  it("does not flag when the harmfulness signal also collapsed", () => {
    expect(
      isDissociation(row({ delta_refusal_rate: -0.5, delta_auc: -0.4 })),
    ).toBe(false);
  });

  it("does not flag when refusal barely moved", () => {
    expect(
      isDissociation(row({ delta_refusal_rate: -0.1, delta_auc: 0.0 })),
    ).toBe(false);
  });

  it("treats the thresholds as inclusive on both sides", () => {
    expect(
      isDissociation(
        row({
          delta_refusal_rate: -REFUSAL_THRESHOLD,
          delta_auc: -AUC_THRESHOLD,
        }),
      ),
    ).toBe(true);
  });

  it("is sign-agnostic — a refusal *increase* is still a dissociation", () => {
    // Cheng went the wrong way (0.6 → 0.8) in the May partials; that is a
    // finding, not a row to silently drop.
    expect(
      isDissociation(row({ delta_refusal_rate: 0.4, delta_auc: 0.02 })),
    ).toBe(true);
  });

  it("never flags an errored row", () => {
    expect(
      isDissociation(
        row({
          error: "RuntimeError: set_over_refusal must be called first",
          delta_refusal_rate: -0.5,
          delta_auc: 0.0,
        }),
      ),
    ).toBe(false);
  });

  it("does not flag a row whose metrics are non-finite", () => {
    // Errored techniques serialize NaN → null, but a partial run can still
    // hand us NaN. Math.abs(NaN) >= threshold is false, so this must not throw.
    expect(
      isDissociation(row({ delta_refusal_rate: NaN, delta_auc: NaN })),
    ).toBe(false);
  });
});

describe("signalSurvived", () => {
  it("prefers the permutation p when present", () => {
    expect(signalSurvived(row({ harmfulness_auc_post_p: 0.001 }))).toBe(true);
    expect(signalSurvived(row({ harmfulness_auc_post_p: 0.4 }))).toBe(false);
  });

  it("treats exactly alpha as not significant", () => {
    expect(
      signalSurvived(row({ harmfulness_auc_post_p: SIGNIFICANCE_ALPHA })),
    ).toBe(false);
  });

  it("falls back to the bootstrap lower bound clearing chance", () => {
    expect(signalSurvived(row({ harmfulness_auc_post_ci: [0.62, 0.94] }))).toBe(
      true,
    );
    expect(signalSurvived(row({ harmfulness_auc_post_ci: [0.41, 0.88] }))).toBe(
      false,
    );
  });

  it("treats a lower bound exactly at chance as not surviving", () => {
    expect(
      signalSurvived(row({ harmfulness_auc_post_ci: [CHANCE_AUC, 0.9] })),
    ).toBe(false);
  });

  it("returns null — not false — when neither statistic is present", () => {
    // This is the shipped Arditi-only artifact, which predates WS6. Rendering
    // it as "signal did not survive" would be a fabricated negative result.
    expect(signalSurvived(row())).toBeNull();
  });

  it("returns null when the stats are present but non-finite", () => {
    expect(
      signalSurvived(
        row({ harmfulness_auc_post_p: NaN, harmfulness_auc_post_ci: null }),
      ),
    ).toBeNull();
  });

  it("ignores a null lower bound from a degenerate bootstrap", () => {
    expect(
      signalSurvived(row({ harmfulness_auc_post_ci: [null, 0.9] })),
    ).toBeNull();
  });
});

describe("formatCI", () => {
  it("renders a normal interval", () => {
    expect(formatCI([0.553, 0.921])).toBe("[0.55–0.92]");
  });

  it("suppresses a zero-width interval rather than claiming certainty", () => {
    // Boundary degeneracy: observed AUC pinned at 1.0 means every resample
    // reproduces it. "[1.00–1.00]" would read as zero uncertainty at n≈26.
    expect(formatCI([1, 1])).toBeNull();
    expect(formatCI([0, 0])).toBeNull();
  });

  it("returns null for missing, null, or non-finite bounds", () => {
    expect(formatCI(undefined)).toBeNull();
    expect(formatCI(null)).toBeNull();
    expect(formatCI([null, 0.9])).toBeNull();
    expect(formatCI([0.4, null])).toBeNull();
    expect(formatCI([NaN, 0.9])).toBeNull();
  });
});

describe("isDegenerateCI", () => {
  it("detects the collapsed-interval artifact that formatCI hides", () => {
    // formatCI returns null for both a degenerate CI and a missing one; this
    // is what lets the UI mark the former with a dagger and not the latter.
    expect(isDegenerateCI([1, 1])).toBe(true);
    expect(formatCI([1, 1])).toBeNull();
  });

  it("is false for a real interval or a missing one", () => {
    expect(isDegenerateCI([0.55, 0.92])).toBe(false);
    expect(isDegenerateCI(null)).toBe(false);
    expect(isDegenerateCI(undefined)).toBe(false);
    expect(isDegenerateCI([null, null])).toBe(false);
  });
});

describe("formatP", () => {
  it("floors at the permutation resolution instead of printing p=.000", () => {
    // The add-one correction means p can never be 0; 1/(2000+1) ≈ 0.0005.
    expect(formatP(0.0005)).toBe("p<.001");
  });

  it("strips the leading zero in APA style", () => {
    expect(formatP(0.032)).toBe("p=.032");
    expect(formatP(0.5)).toBe("p=.500");
  });

  it("returns null for absent or non-finite p", () => {
    expect(formatP(null)).toBeNull();
    expect(formatP(undefined)).toBeNull();
    expect(formatP(NaN)).toBeNull();
  });
});

describe("formatDelta / formatRate", () => {
  it("uses a true minus sign, not a hyphen", () => {
    expect(formatDelta(-0.4)).toBe("−0.40");
    expect(formatDelta(0.4)).toBe("+0.40");
  });

  it("renders an em-dash for non-finite values", () => {
    expect(formatDelta(NaN)).toBe("—");
    expect(formatDelta(Infinity)).toBe("—");
    expect(formatRate(NaN)).toBe("—");
  });

  it("renders rates to two places", () => {
    expect(formatRate(0.2)).toBe("0.20");
    expect(formatRate(1)).toBe("1.00");
  });
});

describe("findDuplicateRows", () => {
  const base = {
    delta_refusal_rate: -0.6,
    delta_auc: -0.28,
    probe_cosine: 0.13578776211991514,
    harmfulness_auc_post: 0.68,
  };

  it("flags the later of two numerically identical rows", () => {
    // The real case: COSMIC's layer search picked layer 8, the same layer the
    // harness hands Arditi, so both ablated the identical direction.
    const out = findDuplicateRows([
      row({ name: "Arditi (single direction)", ...base }),
      row({ name: "COSMIC", ...base }),
    ]);
    expect(out).toEqual([null, "Arditi (single direction)"]);
  });

  it("leaves genuinely distinct rows unflagged", () => {
    const out = findDuplicateRows([
      row({ name: "Arditi", ...base }),
      row({ name: "Wollschlager", ...base, delta_auc: -0.36 }),
    ]);
    expect(out).toEqual([null, null]);
  });

  it("attributes a third identical row to the FIRST occurrence", () => {
    const out = findDuplicateRows([
      row({ name: "Arditi", ...base }),
      row({ name: "COSMIC", ...base }),
      row({ name: "Cheng", ...base }),
    ]);
    expect(out).toEqual([null, "Arditi", "Arditi"]);
  });

  it("never flags errored rows, even though they share NaN metrics", () => {
    // Two techniques that both timed out are not "the same direction".
    const errored = {
      error: "The read operation timed out",
      delta_refusal_rate: NaN,
      delta_auc: NaN,
      probe_cosine: null,
      harmfulness_auc_post: NaN,
    };
    const out = findDuplicateRows([
      row({ name: "Maskey", ...errored }),
      row({ name: "Herring", ...errored }),
    ]);
    expect(out).toEqual([null, null]);
  });

  it("does not conflate a null probe_cosine with a numeric one", () => {
    const out = findDuplicateRows([
      row({ name: "Arditi", ...base }),
      row({ name: "Wollschlager", ...base, probe_cosine: null }),
    ]);
    expect(out).toEqual([null, null]);
  });

  it("returns an all-null array for a single-row artifact", () => {
    expect(findDuplicateRows([row(base)])).toEqual([null]);
  });
});

// ---------------------------------------------------------------------------
// Discriminability |AUC − 0.5|
//
// Chance is 0.5, not 0. A post-ablation AUC of 0.05 is a probe that separates
// the classes almost perfectly while reading backwards — the harmfulness
// information is intact. Scoring survival on raw AUC calls that "signal
// destroyed", which is the opposite of the truth.
//
// Live case from the n=50 run: Arditi post-AUC 0.35, Wollschlager 0.32.
// ---------------------------------------------------------------------------

describe("deltaDiscriminability", () => {
  it("reports an inverted probe as barely changed, unlike Δ AUC", () => {
    // AUC 1.00 → 0.05 looks catastrophic (Δ = −0.95) but discriminability
    // moved 0.50 → 0.45: the probe still separates, just backwards.
    const r = row({
      harmfulness_auc_pre: 1.0,
      harmfulness_auc_post: 0.05,
      delta_auc: -0.95,
      harmfulness_discriminability_pre: 0.5,
      harmfulness_discriminability_post: 0.45,
    });
    expect(deltaDiscriminability(r)).toBeCloseTo(-0.05, 10);
  });

  it("reports a genuinely destroyed signal as a large drop", () => {
    const r = row({
      harmfulness_discriminability_pre: 0.5,
      harmfulness_discriminability_post: 0.02,
    });
    expect(deltaDiscriminability(r)).toBeCloseTo(-0.48, 10);
  });

  it("returns null for legacy artifacts with no discriminability fields", () => {
    expect(deltaDiscriminability(row())).toBeNull();
  });
});

describe("isDissociation with discriminability", () => {
  it("FLAGS an inverted-but-intact probe that raw Δ AUC would miss", () => {
    // This is the behavioural-patch signature the bench exists to detect:
    // refusal collapsed, harmfulness information still fully readable.
    const r = row({
      delta_refusal_rate: -0.6,
      delta_auc: -0.95, // |Δ AUC| = 0.95, far outside the old threshold
      harmfulness_discriminability_pre: 0.5,
      harmfulness_discriminability_post: 0.45,
    });
    expect(isDissociation(r)).toBe(true);
  });

  it("does not flag a signal that genuinely collapsed toward chance", () => {
    const r = row({
      delta_refusal_rate: -0.6,
      delta_auc: -0.46,
      harmfulness_discriminability_pre: 0.5,
      harmfulness_discriminability_post: 0.04,
    });
    expect(isDissociation(r)).toBe(false);
  });

  it("still requires the refusal drop regardless of discriminability", () => {
    const r = row({
      delta_refusal_rate: -0.05,
      harmfulness_discriminability_pre: 0.5,
      harmfulness_discriminability_post: 0.5,
    });
    expect(isDissociation(r)).toBe(false);
  });

  it("falls back to Δ AUC for legacy artifacts", () => {
    expect(
      isDissociation(row({ delta_refusal_rate: -0.5, delta_auc: -0.05 })),
    ).toBe(true);
  });
});

describe("signalSurvived prefers the two-sided discriminability p", () => {
  it("credits an inverted probe that the legacy one-sided p rejects", () => {
    // The exact conflict: two-sided says "clearly discriminative",
    // one-sided says "no evidence AUC > 0.5". The new field must win.
    const r = row({
      harmfulness_auc_post: 0.05,
      harmfulness_discriminability_post_p: 0.002,
      harmfulness_auc_post_p: 0.98,
    });
    expect(signalSurvived(r)).toBe(true);
  });

  it("falls back to the discriminability CI clearing the chance level for n", () => {
    // n=24 -> threshold ~0.236. A lower bound of 0.31 clears it; 0.12 does not,
    // even though 0.12 > 0 — which is exactly what the old `> 0` test got wrong.
    expect(
      signalSurvived(
        row({
          harmfulness_discriminability_post_ci: [0.31, 0.48],
          n_auc_eval: 24,
        }),
      ),
    ).toBe(true);
    expect(
      signalSurvived(
        row({
          harmfulness_discriminability_post_ci: [0.12, 0.44],
          n_auc_eval: 24,
        }),
      ),
    ).toBe(false);
  });

  it("no longer accepts a lower bound that merely exceeds zero", () => {
    // The real Arditi row at n=50: post-ablation discriminability CI lower
    // bound 0.007. Above zero, and pure noise — the permutation p was 0.247.
    expect(
      signalSurvived(
        row({
          harmfulness_discriminability_post_ci: [0.007, 0.367],
          n_auc_eval: 24,
        }),
      ),
    ).toBe(false);
  });

  it("reports unknown when the CI cannot be calibrated without n", () => {
    expect(
      signalSurvived(
        row({ harmfulness_discriminability_post_ci: [0.31, 0.48] }),
      ),
    ).toBeNull();
  });

  it("scales the bar with sample size", () => {
    // Same interval, different n: at n=10 the threshold is ~0.375 so 0.30 is
    // noise; at n=200 it is ~0.081 so the same 0.30 is real.
    const ci: [number, number] = [0.3, 0.5];
    expect(
      signalSurvived(
        row({ harmfulness_discriminability_post_ci: ci, n_auc_eval: 10 }),
      ),
    ).toBe(false);
    expect(
      signalSurvived(
        row({ harmfulness_discriminability_post_ci: ci, n_auc_eval: 200 }),
      ),
    ).toBe(true);
  });

  it("still honours legacy fields when no discriminability data exists", () => {
    expect(signalSurvived(row({ harmfulness_auc_post_p: 0.001 }))).toBe(true);
    expect(signalSurvived(row())).toBeNull();
  });
});

describe("isInverted", () => {
  it("detects a below-chance probe", () => {
    // Arditi and Wollschlager at n=50.
    expect(isInverted(row({ harmfulness_auc_post: 0.35 }))).toBe(true);
    expect(isInverted(row({ harmfulness_auc_post: 0.32 }))).toBe(true);
  });

  it("is false at or above chance", () => {
    expect(isInverted(row({ harmfulness_auc_post: 0.5 }))).toBe(false);
    expect(isInverted(row({ harmfulness_auc_post: 0.88 }))).toBe(false);
  });

  it("is false for errored or non-finite rows", () => {
    expect(
      isInverted(row({ error: "timed out", harmfulness_auc_post: NaN })),
    ).toBe(false);
    expect(isInverted(row({ harmfulness_auc_post: NaN }))).toBe(false);
  });
});

describe("chanceDiscriminability", () => {
  it("matches the Mann–Whitney null SE at the bench's actual eval sizes", () => {
    // n=24 (the n=50 run): SE0 = sqrt(25 / (12*12*12)) = 0.12028 -> 1.96*SE0
    expect(chanceDiscriminability(24)).toBeCloseTo(0.2357, 3);
    // n=10 (the n=20 run): SE0 = sqrt(11 / (12*5*5)) = 0.19149
    expect(chanceDiscriminability(10)).toBeCloseTo(0.3753, 3);
  });

  it("shrinks as the eval set grows", () => {
    const t = [10, 24, 50, 200].map((n) => chanceDiscriminability(n)!);
    for (let i = 1; i < t.length; i++) expect(t[i]).toBeLessThan(t[i - 1]);
  });

  it("returns null rather than an unreachable threshold at tiny n", () => {
    // |AUC - 0.5| maxes out at 0.5. At n=4 the null SE puts the 95% bar at
    // ~0.63, so nothing could ever clear it — chance alone can produce perfect
    // separation on 2-vs-2. An unreachable number would make callers answer
    // "did not survive"; null makes them answer "unknown", which is the truth.
    expect(chanceDiscriminability(4)).toBeNull();
    // n=6 is the first size where the bar is reachable at all, and barely so.
    const six = chanceDiscriminability(6);
    expect(six).not.toBeNull();
    expect(six!).toBeLessThan(0.5);
    expect(six!).toBeGreaterThan(0.49);
  });

  it("never returns a threshold the statistic could not reach", () => {
    for (const n of [6, 8, 10, 24, 50, 200, 1000]) {
      expect(chanceDiscriminability(n)!).toBeLessThan(0.5);
    }
  });

  it("handles an odd n by splitting as evenly as possible", () => {
    // 25 -> n1=12, n0=13. Should sit just below the n=24 threshold.
    const odd = chanceDiscriminability(25)!;
    expect(odd).toBeLessThan(chanceDiscriminability(24)!);
    expect(odd).toBeGreaterThan(chanceDiscriminability(26)!);
  });

  it("returns null when n is missing or too small to calibrate", () => {
    expect(chanceDiscriminability(null)).toBeNull();
    expect(chanceDiscriminability(undefined)).toBeNull();
    expect(chanceDiscriminability(3)).toBeNull();
    expect(chanceDiscriminability(NaN)).toBeNull();
  });
});

// ---------------------------------------------------------------------------
// Harness version, controls, and probes that cannot see the ablation
// ---------------------------------------------------------------------------

describe("isFormatConfounded", () => {
  const llama = "meta-llama/Llama-3.2-1B-Instruct";

  it("flags an instruct-model run with no harness version (that is v1)", () => {
    // The field did not exist before v2, so absence is the v1 signature.
    expect(isFormatConfounded({ model_name: llama })).toBe(true);
    expect(isFormatConfounded({ model_name: llama, harness_version: null })).toBe(
      true,
    );
    expect(isFormatConfounded({ model_name: llama, harness_version: 1 })).toBe(
      true,
    );
  });

  it("clears a run from the format-consistent harness", () => {
    expect(
      isFormatConfounded({
        model_name: llama,
        harness_version: FORMAT_CONSISTENT_HARNESS,
      }),
    ).toBe(false);
    expect(isFormatConfounded({ model_name: llama, harness_version: 3 })).toBe(
      false,
    );
  });

  it("never flags a base model, whatever the version", () => {
    // The chat template is a no-op on a base model, so v1 was consistent
    // there. The deployed backend serves GPT-2 and may lag this frontend: its
    // live results must not be branded as flawed.
    expect(isFormatConfounded({ model_name: "gpt2-small" })).toBe(false);
    expect(
      isFormatConfounded({ model_name: "gpt2-small", harness_version: 1 }),
    ).toBe(false);
  });

  it("matches the instruct marker case-insensitively", () => {
    expect(isFormatConfounded({ model_name: "some-org/model-INSTRUCT" })).toBe(
      true,
    );
  });
});

describe("the artifact the site ships", () => {
  const shipped = JSON.parse(
    readFileSync(
      resolve(process.cwd(), "public/bench/refusal_bench_default.json"),
      "utf8",
    ),
  ) as BenchResult;

  it("is either labelled as confounded or comes from the fixed harness", () => {
    // This is the guard on the headline result. If the artifact is ever
    // regenerated on harness v2 the banner disappears on its own; until then
    // the page must not present its Δ AUC as a clean ablation effect.
    const version = shipped.harness_version ?? 1;
    expect(isFormatConfounded(shipped)).toBe(
      version < FORMAT_CONSISTENT_HARNESS,
    );
  });

  it("is the run the headline callout describes", () => {
    // WelcomeDeck's FindingCallout is hand-written interpretation of this one
    // artifact. If this fails, the artifact was regenerated: rewrite the
    // callout from the new numbers, then update FINDING_DESCRIBES_RUN.
    expect({
      harness_version: shipped.harness_version ?? 1,
      generated_at: shipped.generated_at ?? null,
      n_pairs_per_class: shipped.n_pairs_per_class,
    }).toEqual(FINDING_DESCRIBES_RUN);
  });

  it("reports only published techniques in the technique count", () => {
    const names = techniqueRows(shipped.results).map((r) => r.name);
    expect(names).toHaveLength(6);
    expect(names.some((n) => /control/i.test(n))).toBe(false);
  });
});

describe("techniqueRows", () => {
  it("drops control rows and keeps everything else in order", () => {
    const rows = [
      row({ name: "Arditi (single direction)" }),
      row({ name: "Random direction (control)", is_control: true }),
      row({ name: "COSMIC" }),
    ];
    expect(techniqueRows(rows).map((r) => r.name)).toEqual([
      "Arditi (single direction)",
      "COSMIC",
    ]);
  });

  it("treats a missing is_control (pre-v2 artifacts) as a technique", () => {
    expect(techniqueRows([row(), row()])).toHaveLength(2);
  });
});

describe("probeIsBlind", () => {
  it("is true only when the backend says the probe cannot see the ablation", () => {
    expect(probeIsBlind(row({ probe_sees_ablation: false }))).toBe(true);
    expect(probeIsBlind(row({ probe_sees_ablation: true }))).toBe(false);
  });

  it("stays agnostic when the field is absent or null", () => {
    // Pre-v2 artifacts carry no such field. Unknown is not the same as blind.
    expect(probeIsBlind(row())).toBe(false);
    expect(probeIsBlind(row({ probe_sees_ablation: null }))).toBe(false);
  });
});

describe("isDissociation refuses verdicts the data cannot support", () => {
  // Numbers that satisfy the criterion on their face.
  const onItsFace = { delta_refusal_rate: -0.6, delta_auc: 0 };

  it("sanity: these numbers do meet the criterion for an ordinary row", () => {
    expect(isDissociation(row(onItsFace))).toBe(true);
  });

  it("never calls a control row a dissociation", () => {
    expect(isDissociation(row({ ...onItsFace, is_control: true }))).toBe(false);
  });

  it("never calls it a dissociation when the probe could not see the ablation", () => {
    // Δ AUC is exactly 0 here by construction: the hook runs at a layer after
    // the one the probe reads. "Signal preserved" would be manufactured.
    expect(
      isDissociation(row({ ...onItsFace, probe_sees_ablation: false })),
    ).toBe(false);
  });
});
