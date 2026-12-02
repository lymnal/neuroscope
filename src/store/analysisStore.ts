/**
 * Analysis State Management Store
 * ================================
 *
 * Holds derived analysis results from the Web Worker's generation output.
 * Converts raw TensorWithMetadata arrays into layer-indexed Maps of TensorView
 * for efficient lookup by visualization components.
 *
 * HOW IT WORKS:
 * 1. modelStore.generate() returns a GenerationResult with raw tensors
 * 2. Components call analyze(result) to populate this store
 * 3. Bridge functions group tensors by layer at the selected step
 * 4. UI components read attentions/hiddenStates Maps and selection state
 *
 * @module store/analysisStore
 */

import { create } from "zustand";
import { TensorView } from "@/analysis/utils/tensor";
import type { GenerationResult } from "@/engine/types";
import {
  attentionsToLayerMap,
  hiddenStatesToLayerMap,
} from "@/lib/tensorBridge";
import {
  classifyAttentionHead,
  computeAttentionEntropy,
  analyzeAllLayers,
} from "@/analysis/attention";
import type { AttentionPattern } from "@/analysis/attention";
import {
  AnalysisCancelled,
  ALL_HEADS_ROUTE,
  getAttention,
  getAttentionHeads,
  getBackendRoutes,
  getLogitLens,
  getGradients,
  getHealth,
  loadModel as apiLoadModel,
  BACKEND_DEFAULT_MODEL,
  getContrastivePairs,
  getSteeringVector,
  generateSteered,
  ablateDirection,
  type LogitLensResponse,
  type GradientsResponse,
  type ContrastivePairsResponse,
  type SteeringVectorResponse,
  type SteeredGenerationResponse,
  type AblationResponse,
} from "@/lib/api";

export interface HeadGridCell {
  layer: number;
  head: number;
  pattern: AttentionPattern;
  entropy: number;
  isInduction: boolean;
  inductionScore: number;
}

/** One head's pattern, read on its own from a backend that cannot send all. */
export interface SingleHeadRead {
  layer: number;
  head: number;
  tokens: string[];
  /** pattern[query][key] */
  pattern: number[][];
}

/**
 * Classify every head in a set of attention tensors.
 *
 * Layer and head counts come from the tensors themselves, not a hardcoded
 * 12 × 12, so the grid also works for other models.
 */
export function buildHeadGrid(
  attentions: Map<number, TensorView>,
  tokens: string[],
): HeadGridCell[][] {
  const inductionResults = analyzeAllLayers(attentions, tokens, 0.3);
  const inductionScores = new Map(
    inductionResults.map((r) => [`${r.layer}-${r.head}`, r.score]),
  );

  const grid: HeadGridCell[][] = [];
  const layerKeys = [...attentions.keys()].sort((a, b) => a - b);
  for (const layer of layerKeys) {
    const layerTensor = attentions.get(layer);
    if (!layerTensor) continue;

    // layerTensor shape is [numHeads, seq, seq].
    const numHeads = layerTensor.shape[0];
    const seqLen = layerTensor.shape[1];
    const entropyTensor = computeAttentionEntropy(layerTensor);
    const layerRow: HeadGridCell[] = [];

    for (let head = 0; head < numHeads; head++) {
      const headData = new Float32Array(seqLen * seqLen);
      for (let i = 0; i < seqLen; i++) {
        for (let j = 0; j < seqLen; j++) {
          headData[i * seqLen + j] = layerTensor.get(head, i, j);
        }
      }
      const headTensor = new TensorView(headData, [seqLen, seqLen]);
      const key = `${layer}-${head}`;
      const isInduction = inductionScores.has(key);

      layerRow.push({
        layer,
        head,
        pattern: isInduction
          ? "induction"
          : classifyAttentionHead(headTensor, tokens),
        entropy: entropyTensor.get(head),
        isInduction,
        inductionScore: inductionScores.get(key) ?? 0,
      });
    }

    grid.push(layerRow);
  }
  return grid;
}

/**
 * patterns[layer][head][query][key] from the backend, as the per-layer
 * tensors the analysis code takes. Throws on a ragged response, so a
 * malformed one fails loudly here and not as a half-drawn grid.
 */
export function patternsToLayerMap(
  patterns: number[][][][],
  seqLen: number,
): Map<number, TensorView> {
  const map = new Map<number, TensorView>();
  patterns.forEach((layer, l) => {
    const numHeads = layer.length;
    const data = new Float32Array(numHeads * seqLen * seqLen);
    layer.forEach((head, h) => {
      if (head.length !== seqLen) {
        throw new Error(
          `attention for layer ${l}, head ${h} has ${head.length} rows; expected ${seqLen}`,
        );
      }
      head.forEach((row, i) => {
        if (row.length !== seqLen) {
          throw new Error(
            `attention for layer ${l}, head ${h}, row ${i} has ${row.length} weights; expected ${seqLen}`,
          );
        }
        data.set(row, (h * seqLen + i) * seqLen);
      });
    });
    map.set(l, new TensorView(data, [numHeads, seqLen, seqLen]));
  });
  return map;
}

/**
 * The head to show first after a read: the strongest induction head if the
 * prompt has one, else the most sharply focused previous-token head. Null
 * when the grid has neither, and the selection is then left where it was.
 *
 * Layer 0, head 0 was the old default. On real GPT-2 attention it is one of
 * the 120-odd heads that rest on the start marker, so the first heatmap a
 * visitor saw was a single lit column.
 */
export function pickStartingHead(
  grid: HeadGridCell[][],
): { layer: number; head: number } | null {
  const cells = grid.flat();
  const induction = cells
    .filter((c) => c.isInduction)
    .sort((a, b) => b.inductionScore - a.inductionScore)[0];
  if (induction) return { layer: induction.layer, head: induction.head };
  const previous = cells
    .filter((c) => c.pattern === "previous_token")
    .sort((a, b) => a.entropy - b.entropy)[0];
  return previous ? { layer: previous.layer, head: previous.head } : null;
}

interface AnalysisState {
  // ─────────────────────────────────────────────────────────────────────────
  // STATE
  // ─────────────────────────────────────────────────────────────────────────

  /** Attention data grouped by layer (step 0 = prompt-only forward pass) */
  attentions: Map<number, TensorView> | null;

  /** Hidden states grouped by layer */
  hiddenStates: Map<number, TensorView> | null;

  /** Token labels from the generation result */
  tokens: string[];

  /** Currently selected transformer layer */
  selectedLayer: number;

  /** Currently selected attention head */
  selectedHead: number;

  /** Currently selected generation step */
  selectedStep: number;

  /** Head classification grid: [layer][head] */
  headGrid: HeadGridCell[][] | null;

  /**
   * Where the attention on screen came from. The in-browser model returns
   * next-token scores only (its ONNX export has no attention outputs), so in
   * practice this is "backend"; "browser" stays for a model build that does
   * return them.
   */
  attentionSource: "browser" | "backend" | null;
  /** The prompt the backend attention was read for. */
  attentionPrompt: string | null;
  /**
   * Whether the connected backend can return every head in one request.
   * Null until it has been asked. A backend deployed before that route
   * existed answers one head per request, and the page reads them singly.
   */
  backendAllHeads: boolean | null;
  /** The head read on its own from such a backend. */
  singleHead: SingleHeadRead | null;

  // Backend state
  //
  // "waking" is its own state because the free HF Space sleeps after ~48h idle
  // and takes 30-60s to cold-start. Without it a first-time visitor sees
  // "unreachable" — indistinguishable from genuinely broken — for the whole
  // wake. See checkBackend below.
  backendStatus: "unknown" | "waking" | "connected" | "disconnected";
  /** Model the *backend* holds, e.g. "gpt2-small". Null until /load succeeds. */
  backendModel: string | null;
  logitLensResult: LogitLensResponse | null;
  gradientResult: GradientsResponse | null;
  backendError: string | null;

  // Steering state
  contrastivePairs: ContrastivePairsResponse | null;
  steeringVector: SteeringVectorResponse | null;
  steeredResult: SteeredGenerationResponse | null;
  steeringLayer: number;
  steeringAlpha: number;

  // Ablation state — uses steeringVector as the direction to project out
  ablatedResult: AblationResponse | null;

  // ─────────────────────────────────────────────────────────────────────────
  // ACTIONS
  // ─────────────────────────────────────────────────────────────────────────

  /** Convert a GenerationResult into layer-indexed Maps and store token labels */
  analyze: (result: GenerationResult) => void;

  /** Update the selected layer index */
  setSelectedLayer: (layer: number) => void;

  /** Update the selected attention head index */
  setSelectedHead: (head: number) => void;

  /** Update the selected generation step index */
  setSelectedStep: (step: number) => void;

  /** Clear all analysis state back to defaults */
  reset: () => void;

  // Backend actions
  checkBackend: () => Promise<void>;
  /** Read every head's attention for the prompt from the backend. */
  readAttention: (prompt: string) => Promise<void>;
  /** Read one head's attention, for a backend that cannot send them all. */
  readAttentionHead: (
    prompt: string,
    layer: number,
    head: number,
  ) => Promise<void>;
  runLogitLens: (prompt: string) => Promise<void>;
  runGradients: (prompt: string, targetToken: string) => Promise<void>;

  // Steering actions
  fetchContrastivePairs: () => Promise<void>;
  computeSteeringVector: (
    positive: string[],
    negative: string[],
    layer: number,
  ) => Promise<void>;
  runSteeredGeneration: (prompt: string) => Promise<void>;
  setSteeringLayer: (layer: number) => void;
  setSteeringAlpha: (alpha: number) => void;

  // Ablation actions
  runAblation: (prompt: string) => Promise<void>;
}

const initialState = {
  attentions: null,
  hiddenStates: null,
  tokens: [],
  selectedLayer: 0,
  selectedHead: 0,
  selectedStep: 0,
  headGrid: null,
  attentionSource: null,
  attentionPrompt: null,
  backendAllHeads: null,
  singleHead: null,
  backendStatus: "unknown" as const,
  backendModel: null,
  logitLensResult: null,
  gradientResult: null,
  backendError: null,
  contrastivePairs: null,
  steeringVector: null,
  steeredResult: null,
  steeringLayer: 6,
  steeringAlpha: 1.0,
  ablatedResult: null,
} as const;

export const useAnalysisStore = create<AnalysisState>((set, get) => ({
  // Initial state
  attentions: initialState.attentions,
  hiddenStates: initialState.hiddenStates,
  tokens: [...initialState.tokens],
  selectedLayer: initialState.selectedLayer,
  selectedHead: initialState.selectedHead,
  selectedStep: initialState.selectedStep,
  headGrid: initialState.headGrid,
  attentionSource: initialState.attentionSource as AnalysisState["attentionSource"],
  attentionPrompt: initialState.attentionPrompt as string | null,
  backendAllHeads: initialState.backendAllHeads as boolean | null,
  singleHead: initialState.singleHead as SingleHeadRead | null,
  backendStatus: initialState.backendStatus,
  backendModel: initialState.backendModel,
  logitLensResult: initialState.logitLensResult,
  gradientResult: initialState.gradientResult,
  backendError: initialState.backendError,
  contrastivePairs: initialState.contrastivePairs,
  steeringVector: initialState.steeringVector,
  steeredResult: initialState.steeredResult,
  steeringLayer: initialState.steeringLayer,
  steeringAlpha: initialState.steeringAlpha,
  ablatedResult: initialState.ablatedResult,

  analyze: (result: GenerationResult) => {
    const attentions = attentionsToLayerMap(result.attentions ?? [], 0);
    const hiddenStates = hiddenStatesToLayerMap(result.hiddenStates ?? [], 0);

    // Step-0 attention/hidden states come from the PROMPT-ONLY forward pass,
    // so their sequence length is the prompt length — not prompt+generated.
    // result.tokens holds the full sequence (prompt + generated tokens); slice
    // it to the step-0 length before any attention math. Otherwise
    // detectInductionHeads / classifyAttentionHead throw on the
    // token-count-vs-seqLen mismatch, and the throw (caught in
    // App.handleGenerate) silently clears the whole panel — the original bug.
    //
    // The in-browser model usually returns no attention at all. Attention
    // already read from the backend then stays on screen: a generation that
    // carries none is not a reason to blank the panel.
    if (attentions.size === 0) {
      set({ hiddenStates });
      return;
    }

    const firstAttn = attentions.values().next().value as TensorView;
    const stepTokens = result.tokens.slice(0, firstAttn.shape[1]);

    set({
      attentions,
      hiddenStates,
      tokens: stepTokens,
      selectedLayer: 0,
      selectedHead: 0,
      headGrid: stepTokens.length > 0 ? buildHeadGrid(attentions, stepTokens) : null,
      attentionSource: "browser",
      attentionPrompt: null,
      singleHead: null,
    });
  },

  setSelectedLayer: (layer: number) => {
    set({ selectedLayer: layer });
  },

  setSelectedHead: (head: number) => {
    set({ selectedHead: head });
  },

  setSelectedStep: (step: number) => {
    set({ selectedStep: step });
  },

  checkBackend: async () => {
    // Two steps, and the second one is the whole point. A bare health check
    // passes against a backend holding no model, which is exactly the state a
    // freshly-woken Space is in — every downstream panel then fails with
    // "No model loaded. Call load_model() first." The visitor sees a green
    // status light and four broken sections. So: ping, then load.
    set({ backendStatus: "waking", backendError: null });
    try {
      await getHealth();
    } catch {
      set({
        backendStatus: "disconnected",
        backendModel: null,
        backendError:
          "Backend unreachable. If this is the public deploy, the free Space " +
          "may be cold-starting — retry in a minute.",
      });
      return;
    }

    // Which routes this backend has. It is deployed by hand and can be older
    // than the page; nothing of the visitor's is sent to find out. A backend
    // that will not say is treated as the older kind.
    getBackendRoutes()
      .then((routes) =>
        set({ backendAllHeads: routes.includes(ALL_HEADS_ROUTE) }),
      )
      .catch(() => set({ backendAllHeads: false }));

    try {
      // 180s: a cold Space downloads gpt2-small from the Hub on first load.
      const res = await apiLoadModel(BACKEND_DEFAULT_MODEL, 180_000);
      set({
        backendStatus: "connected",
        backendModel: res.model ?? BACKEND_DEFAULT_MODEL,
        backendError: null,
      });
    } catch (e) {
      // Reachable but model-less. Degraded, not dead: the cached bench table
      // in §VII still renders, so say what does and doesn't work.
      set({
        backendStatus: "connected",
        backendModel: null,
        backendError:
          `Backend is up but could not load ${BACKEND_DEFAULT_MODEL} ` +
          `(${e instanceof Error ? e.message : String(e)}). Layer predictions, ` +
          `token importance and steering need it; the cached bench still renders.`,
      });
    }
  },

  readAttention: async (prompt: string) => {
    try {
      set({ backendError: null });
      const res = await getAttentionHeads(prompt);
      const attentions = patternsToLayerMap(res.patterns, res.tokens.length);
      const headGrid = buildHeadGrid(attentions, res.tokens);
      const start = pickStartingHead(headGrid);
      set({
        attentions,
        tokens: res.tokens,
        headGrid,
        attentionSource: "backend",
        attentionPrompt: prompt,
        singleHead: null,
        ...(start
          ? { selectedLayer: start.layer, selectedHead: start.head }
          : {}),
      });
    } catch (e) {
      if (!(e instanceof AnalysisCancelled)) set({ backendError: String(e) });
    }
  },

  readAttentionHead: async (prompt: string, layer: number, head: number) => {
    try {
      set({ backendError: null });
      const res = await getAttention(prompt, layer, head);
      set({
        singleHead: {
          layer: res.layer,
          head: res.head,
          tokens: res.tokens,
          pattern: res.pattern,
        },
        attentions: null,
        headGrid: null,
        tokens: res.tokens,
        attentionSource: "backend",
        attentionPrompt: prompt,
      });
    } catch (e) {
      if (!(e instanceof AnalysisCancelled)) set({ backendError: String(e) });
    }
  },

  runLogitLens: async (prompt: string) => {
    try {
      set({ backendError: null });
      const result = await getLogitLens(prompt);
      set({ logitLensResult: result });
    } catch (e) {
      if (!(e instanceof AnalysisCancelled)) set({ backendError: String(e) });
    }
  },

  runGradients: async (prompt: string, targetToken: string) => {
    try {
      set({ backendError: null });
      const result = await getGradients(prompt, targetToken);
      set({ gradientResult: result });
    } catch (e) {
      if (!(e instanceof AnalysisCancelled)) set({ backendError: String(e) });
    }
  },

  fetchContrastivePairs: async () => {
    try {
      set({ backendError: null });
      const result = await getContrastivePairs();
      set({ contrastivePairs: result });
    } catch (e) {
      set({ backendError: String(e) });
    }
  },

  computeSteeringVector: async (
    positive: string[],
    negative: string[],
    layer: number,
  ) => {
    try {
      set({ backendError: null });
      const result = await getSteeringVector(positive, negative, layer);
      set({ steeringVector: result, steeringLayer: layer });
    } catch (e) {
      if (!(e instanceof AnalysisCancelled)) set({ backendError: String(e) });
    }
  },

  runSteeredGeneration: async (prompt: string) => {
    const state = get();
    if (!state.steeringVector) return;
    try {
      set({ backendError: null });
      const result = await generateSteered(
        prompt,
        state.steeringVector.vector,
        state.steeringAlpha,
        state.steeringLayer,
      );
      set({ steeredResult: result });
    } catch (e) {
      if (!(e instanceof AnalysisCancelled)) set({ backendError: String(e) });
    }
  },

  setSteeringLayer: (layer: number) => set({ steeringLayer: layer }),
  setSteeringAlpha: (alpha: number) => set({ steeringAlpha: alpha }),

  runAblation: async (prompt: string) => {
    const state = get();
    if (!state.steeringVector) return;
    try {
      set({ backendError: null });
      const result = await ablateDirection(
        prompt,
        state.steeringVector.vector,
        state.steeringLayer,
      );
      set({ ablatedResult: result });
    } catch (e) {
      if (!(e instanceof AnalysisCancelled)) set({ backendError: String(e) });
    }
  },

  reset: () => {
    set({
      attentions: initialState.attentions,
      hiddenStates: initialState.hiddenStates,
      tokens: [...initialState.tokens],
      selectedLayer: initialState.selectedLayer,
      selectedHead: initialState.selectedHead,
      selectedStep: initialState.selectedStep,
      headGrid: initialState.headGrid,
      attentionSource: initialState.attentionSource,
      attentionPrompt: initialState.attentionPrompt,
      singleHead: initialState.singleHead,
      // keep backendAllHeads: it describes the backend, not an analysis
      logitLensResult: null,
      gradientResult: null,
      backendError: null,
      // keep backendStatus as-is (don't reset connection state)
      contrastivePairs: null, // keep pairs (they don't change)
      steeringVector: null,
      steeredResult: null,
      ablatedResult: null,
    });
  },
}));
