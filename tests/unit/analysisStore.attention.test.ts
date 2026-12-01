/**
 * Attention read from the backend.
 *
 * The model in the browser tab returns next-token scores and no attention
 * (its ONNX export has no such outputs), so the attention panels were empty
 * after every real generation. They now read attention from the backend.
 * These tests pin that path: what a read stores, that a later generation
 * does not wipe it, and how the page finds out what the backend can answer.
 */

import { beforeEach, describe, expect, it, vi } from "vitest";

vi.mock("@/lib/api", async (importOriginal) => {
  const actual = await importOriginal<typeof import("@/lib/api")>();
  return {
    ...actual,
    getAttentionHeads: vi.fn(),
    getAttention: vi.fn(),
    getBackendRoutes: vi.fn(),
    getHealth: vi.fn(),
    loadModel: vi.fn(),
  };
});

import * as api from "@/lib/api";
import {
  buildHeadGrid,
  patternsToLayerMap,
  pickStartingHead,
  useAnalysisStore,
  type HeadGridCell,
} from "@/store/analysisStore";
import type { GenerationResult } from "@/engine/types";

const TOKENS = ["<|endoftext|>", "The", " cat", " sat"];

/** Every word looks at the start marker. */
const RESTING = [
  [1, 0, 0, 0],
  [1, 0, 0, 0],
  [1, 0, 0, 0],
  [1, 0, 0, 0],
];
/** Every word looks at the one before it. */
const PREVIOUS = [
  [1, 0, 0, 0],
  [1, 0, 0, 0],
  [0, 1, 0, 0],
  [0, 0, 1, 0],
];

/** 2 layers × 2 heads; the only head with a job is layer 1, head 0. */
const PATTERNS = [
  [RESTING, RESTING],
  [PREVIOUS, RESTING],
];

const response = () => ({
  prompt: "The cat sat",
  tokens: TOKENS,
  n_layers: 2,
  n_heads: 2,
  patterns: PATTERNS,
});

function cell(over: Partial<HeadGridCell>): HeadGridCell {
  return {
    layer: 0,
    head: 0,
    pattern: "first_token",
    entropy: 0,
    isInduction: false,
    inductionScore: 0,
    ...over,
  };
}

beforeEach(() => {
  vi.mocked(api.getAttentionHeads).mockReset();
  vi.mocked(api.getAttention).mockReset();
  vi.mocked(api.getBackendRoutes).mockReset();
  vi.mocked(api.getHealth).mockReset();
  vi.mocked(api.loadModel).mockReset();
  useAnalysisStore.getState().reset();
  useAnalysisStore.setState({ backendAllHeads: null, backendError: null });
});

describe("patternsToLayerMap", () => {
  it("lays each layer out as [heads, seq, seq]", () => {
    const map = patternsToLayerMap(PATTERNS, 4);
    expect([...map.keys()]).toEqual([0, 1]);
    const layer1 = map.get(1)!;
    expect([...layer1.shape]).toEqual([2, 4, 4]);
    // head 0 of layer 1 is PREVIOUS: " cat" (2) looks at "The" (1).
    expect(layer1.get(0, 2, 1)).toBe(1);
    expect(layer1.get(0, 2, 0)).toBe(0);
    // head 1 of layer 1 is RESTING: " cat" looks at the start marker.
    expect(layer1.get(1, 2, 0)).toBe(1);
  });

  it("refuses a response whose rows do not match the token count", () => {
    const ragged = [[[[1, 0], [1, 0]]]];
    expect(() => patternsToLayerMap(ragged, 4)).toThrow(/expected 4/);
    const shortRow = [[[[1, 0, 0, 0], [1, 0, 0], [1, 0, 0, 0], [1, 0, 0, 0]]]];
    expect(() => patternsToLayerMap(shortRow, 4)).toThrow(/row 1 has 3/);
  });

  it("refuses a head with rows missing, even when each row is full width", () => {
    // Without this the missing rows would be read as zeros: words that look
    // at nothing, drawn as if the model had said so.
    const twoRows = [[[[1, 0, 0, 0], [1, 0, 0, 0]]]];
    expect(() => patternsToLayerMap(twoRows, 4)).toThrow(/has 2 rows; expected 4/);
  });
});

describe("pickStartingHead", () => {
  it("prefers the strongest induction head", () => {
    const grid = [
      [
        cell({ head: 0, pattern: "previous_token", entropy: 0.1 }),
        cell({ head: 1, pattern: "induction", isInduction: true, inductionScore: 0.4 }),
      ],
      [
        cell({ layer: 1, head: 0, pattern: "induction", isInduction: true, inductionScore: 0.9 }),
        cell({ layer: 1, head: 1 }),
      ],
    ];
    expect(pickStartingHead(grid)).toEqual({ layer: 1, head: 0 });
  });

  it("otherwise takes the most sharply focused previous-token head", () => {
    const grid = [
      [
        cell({ head: 0, pattern: "previous_token", entropy: 0.8 }),
        cell({ head: 1, pattern: "previous_token", entropy: 0.05 }),
      ],
    ];
    expect(pickStartingHead(grid)).toEqual({ layer: 0, head: 1 });
  });

  it("has no opinion when no head has a job", () => {
    expect(pickStartingHead([[cell({}), cell({ head: 1, pattern: "other" })]])).toBeNull();
  });
});

describe("readAttention", () => {
  it("stores the patterns, the backend's tokens and a classified grid", async () => {
    vi.mocked(api.getAttentionHeads).mockResolvedValue(response());

    await useAnalysisStore.getState().readAttention("The cat sat");

    const state = useAnalysisStore.getState();
    expect(api.getAttentionHeads).toHaveBeenCalledWith("The cat sat");
    expect(state.attentionSource).toBe("backend");
    expect(state.attentionPrompt).toBe("The cat sat");
    expect(state.tokens).toEqual(TOKENS);
    expect(state.attentions!.size).toBe(2);
    expect(state.headGrid!.map((row) => row.map((c) => c.pattern))).toEqual([
      ["first_token", "first_token"],
      ["previous_token", "first_token"],
    ]);
  });

  it("opens on the head with a job, not on layer 0, head 0", async () => {
    vi.mocked(api.getAttentionHeads).mockResolvedValue(response());

    await useAnalysisStore.getState().readAttention("The cat sat");

    const { selectedLayer, selectedHead } = useAnalysisStore.getState();
    expect([selectedLayer, selectedHead]).toEqual([1, 0]);
  });

  it("changes nothing when the visitor declines to send the prompt", async () => {
    vi.mocked(api.getAttentionHeads).mockRejectedValue(new api.AnalysisCancelled());

    await useAnalysisStore.getState().readAttention("The cat sat");

    const state = useAnalysisStore.getState();
    expect(state.attentions).toBeNull();
    expect(state.headGrid).toBeNull();
    expect(state.backendError).toBeNull();
  });

  it("reports a refused request and keeps what was on screen", async () => {
    vi.mocked(api.getAttentionHeads).mockResolvedValueOnce(response());
    await useAnalysisStore.getState().readAttention("The cat sat");

    vi.mocked(api.getAttentionHeads).mockRejectedValueOnce(
      new Error("prompt is 90 tokens; attention for every head at once is limited to 64"),
    );
    await useAnalysisStore.getState().readAttention("a much longer prompt");

    const state = useAnalysisStore.getState();
    expect(state.backendError).toContain("limited to 64");
    expect(state.attentionPrompt).toBe("The cat sat");
    expect(state.headGrid).not.toBeNull();
  });

  it("reports a malformed response instead of drawing half a grid", async () => {
    vi.mocked(api.getAttentionHeads).mockResolvedValue({
      ...response(),
      patterns: [[[[1, 0], [1, 0]]]],
    });

    await useAnalysisStore.getState().readAttention("The cat sat");

    const state = useAnalysisStore.getState();
    expect(state.backendError).toMatch(/expected 4/);
    expect(state.headGrid).toBeNull();
  });
});

describe("analyze after a backend read", () => {
  const generationWithoutAttention = (): GenerationResult => ({
    text: " on the mat",
    tokens: ["The", " cat", " sat", " on", " the", " mat"],
    tokenIds: [1, 2, 3, 4, 5, 6],
    newTokenCount: 3,
  });

  it("keeps the backend's attention when the generation carries none", async () => {
    vi.mocked(api.getAttentionHeads).mockResolvedValue(response());
    await useAnalysisStore.getState().readAttention("The cat sat");

    expect(() =>
      useAnalysisStore.getState().analyze(generationWithoutAttention()),
    ).not.toThrow();

    const state = useAnalysisStore.getState();
    expect(state.attentionSource).toBe("backend");
    expect(state.tokens).toEqual(TOKENS);
    expect(state.headGrid).not.toBeNull();
    expect([state.selectedLayer, state.selectedHead]).toEqual([1, 0]);
  });

  it("leaves the panels empty, not broken, when nothing has been read", () => {
    useAnalysisStore.getState().analyze(generationWithoutAttention());

    const state = useAnalysisStore.getState();
    expect(state.attentions).toBeNull();
    expect(state.headGrid).toBeNull();
    expect(state.attentionSource).toBeNull();
  });
});

describe("readAttentionHead", () => {
  it("stores one head for a backend that cannot send them all", async () => {
    vi.mocked(api.getAttention).mockResolvedValue({
      prompt: "The cat sat",
      tokens: TOKENS,
      layer: 1,
      head: 0,
      pattern: PREVIOUS,
    });

    await useAnalysisStore.getState().readAttentionHead("The cat sat", 1, 0);

    const state = useAnalysisStore.getState();
    expect(api.getAttention).toHaveBeenCalledWith("The cat sat", 1, 0);
    expect(state.singleHead).toEqual({
      layer: 1,
      head: 0,
      tokens: TOKENS,
      pattern: PREVIOUS,
    });
    expect(state.tokens).toEqual(TOKENS);
    // One head is not a map of all of them.
    expect(state.headGrid).toBeNull();
    expect(state.attentions).toBeNull();
  });

  it("takes down a map read earlier, which may be for another prompt", async () => {
    vi.mocked(api.getAttentionHeads).mockResolvedValue(response());
    await useAnalysisStore.getState().readAttention("The cat sat");
    expect(useAnalysisStore.getState().headGrid).not.toBeNull();

    vi.mocked(api.getAttention).mockResolvedValue({
      prompt: "A dog ran",
      tokens: ["<|endoftext|>", "A", " dog", " ran"],
      layer: 0,
      head: 1,
      pattern: RESTING,
    });
    await useAnalysisStore.getState().readAttentionHead("A dog ran", 0, 1);

    const state = useAnalysisStore.getState();
    expect(state.headGrid).toBeNull();
    expect(state.attentions).toBeNull();
    expect(state.attentionPrompt).toBe("A dog ran");
  });
});

describe("checkBackend", () => {
  const flush = () => new Promise((resolve) => setTimeout(resolve, 0));

  beforeEach(() => {
    vi.mocked(api.getHealth).mockResolvedValue({ status: "ok", service: "x" });
    vi.mocked(api.loadModel).mockResolvedValue({ model: "gpt2-small", status: "loaded" });
  });

  it("learns that the backend can send every head at once", async () => {
    vi.mocked(api.getBackendRoutes).mockResolvedValue(["/", "/attention", "/attention-heads"]);
    await useAnalysisStore.getState().checkBackend();
    await flush();
    expect(useAnalysisStore.getState().backendAllHeads).toBe(true);
  });

  it("treats a backend without the route as the older kind", async () => {
    vi.mocked(api.getBackendRoutes).mockResolvedValue(["/", "/attention"]);
    await useAnalysisStore.getState().checkBackend();
    await flush();
    expect(useAnalysisStore.getState().backendAllHeads).toBe(false);
  });

  it("treats a backend that will not list its routes as the older kind", async () => {
    vi.mocked(api.getBackendRoutes).mockRejectedValue(new Error("404"));
    await useAnalysisStore.getState().checkBackend();
    await flush();
    const state = useAnalysisStore.getState();
    expect(state.backendAllHeads).toBe(false);
    // Not being able to list routes is not a failure of the connection.
    expect(state.backendStatus).toBe("connected");
    expect(state.backendError).toBeNull();
  });
});

describe("buildHeadGrid", () => {
  it("sizes the grid from the tensors", () => {
    const grid = buildHeadGrid(patternsToLayerMap(PATTERNS, 4), TOKENS);
    expect(grid.length).toBe(2);
    expect(grid[0].length).toBe(2);
    expect(grid[1][0]).toMatchObject({ layer: 1, head: 0, pattern: "previous_token" });
  });
});
