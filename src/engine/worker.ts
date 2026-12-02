/**
 * Web Worker for Model Inference
 * ================================
 *
 * This file runs in a separate thread (Web Worker) to keep the UI responsive
 * while loading and running the GPT-2 model. Without this, loading a 500MB
 * model would freeze the browser.
 *
 * HOW IT WORKS:
 * 1. The main thread (App.tsx) creates a Worker pointing to this file
 * 2. Comlink wraps the worker to make method calls feel like normal async functions
 * 3. When you call worker.loadModel(), this file downloads the model in the background
 * 4. When you call worker.tokenize(text), this file processes the text using the model
 *
 * KEY FUNCTIONS:
 * - loadModel(modelId)  : Downloads and initializes the GPT-2 model (~500MB)
 * - unloadModel()       : Frees memory by removing the model
 * - getStatus()         : Returns current state ('idle'|'loading'|'ready'|'error')
 * - tokenize(text)      : Converts text to tokens (e.g., "Hello" → [15496])
 * - generate(prompt)    : Generates new text from a prompt
 *
 * WHY A WEB WORKER?
 * - ML models are CPU-intensive and would block the main thread
 * - Workers run in parallel, keeping button clicks and animations smooth
 * - Transformers.js uses WASM which benefits from dedicated thread time
 *
 * COMMUNICATION:
 * - Uses Comlink library for type-safe RPC (Remote Procedure Calls)
 * - Progress callbacks use Comlink.proxy() to work across the thread boundary
 *
 * @module engine/worker
 */

import * as Comlink from "comlink";
// import { pipeline, env, type TextGenerationPipeline } from '@huggingface/transformers';
import {
  env,
  pipeline,
  AutoTokenizer,
  GPT2LMHeadModel,
  PreTrainedTokenizer,
  PreTrainedModel,
  Tensor,
} from "@huggingface/transformers";
import type {
  ModelWorkerAPI,
  ModelId,
  ModelStatus,
  LoadProgress,
  TokenizationResult,
  GenerateOptions,
  GenerationResult,
  PipelineFactory,
  PipelineInterface,
} from "./types";

// ============================================================================
// TRANSFORMERS.JS CONFIGURATION
// ============================================================================

/**
 * Configure transformers.js runtime behavior.
 * - allowLocalModels: false - Only load from Hugging Face CDN
 * - useBrowserCache: true - Cache model files in browser for faster reload
 */
env.allowLocalModels = false;
env.useBrowserCache = true;
// env.backends.onnx.wasm.threads = 1;

// ============================================================================
// PIPELINE FACTORY (Dependency Injection for Testing)
// ============================================================================

/**
 * Default pipeline factory that wraps the real transformers.js pipeline.
 * In production, this is used. In tests, it can be swapped with a mock.
 */
const defaultPipelineFactory: PipelineFactory = {
  async create(task, modelId, config) {
    // Use type assertion to bridge our generic interface with transformers.js specific types
    // eslint-disable-next-line @typescript-eslint/no-explicit-any
    const options: any = {
      dtype: config.dtype,
      device: config.device,
    };
    if (config.progress_callback) {
      options.progress_callback = config.progress_callback;
    }
    return (await pipeline(
      task,
      modelId,
      options,
    )) as unknown as PipelineInterface;
  },
};

/** Current factory - can be swapped for testing */
let currentPipelineFactory: PipelineFactory = defaultPipelineFactory;

/**
 * Override the pipeline factory (used by tests).
 * @internal
 */
function setPipelineFactory(factory: PipelineFactory): void {
  currentPipelineFactory = factory;
}

/**
 * Reset to default factory.
 * @internal
 */
function resetPipelineFactory(): void {
  currentPipelineFactory = defaultPipelineFactory;
}

/**
 * Read the active factory.
 *
 * NOTE — the DI seam is currently vestigial: `loadModel` below constructs
 * `GPT2LMHeadModel`/`AutoTokenizer` directly rather than going through the
 * factory, so swapping the factory does not (yet) redirect model loading.
 * The accessor exists so the seam is observable from tests and so the
 * set/reset pair has a reader; wiring `loadModel` through it is a separate,
 * behaviour-changing task.
 * @internal
 */
function getPipelineFactory(): PipelineFactory {
  return currentPipelineFactory;
}

/**
 * Map a transformers.js progress status onto our narrower `LoadProgress`
 * vocabulary. transformers emits 'initiate' | 'download' | 'progress' |
 * 'done' | 'ready'; `LoadProgress` only models 'downloading' | 'loading' |
 * 'ready'. The previous code cast the raw string straight across, which
 * type-checked only because of the assertion and put values like 'initiate'
 * into a field typed as never holding them.
 */
function toLoadStatus(status: string): LoadProgress["status"] {
  switch (status) {
    case "download":
    case "downloading":
    case "progress":
      return "downloading";
    case "ready":
      return "ready";
    default:
      // 'initiate', 'done', and anything a future minor adds.
      return "loading";
  }
}

// helper to clean up the double token problem in greedy decoding
function sampleToken(logits: Float32Array, temperature: number): number {
  // 1. Handle Temperature
  // If temp is very low, fall back to Greedy (Argmax) for stability
  if (temperature < 0.1) {
    let maxLogit = -Infinity;
    let maxIdx = 0;
    for (let i = 0; i < logits.length; i++) {
      if (logits[i] > maxLogit) {
        maxLogit = logits[i];
        maxIdx = i;
      }
    }
    return maxIdx;
  }

  // 2. Apply Temperature & Numerical Stability
  // We subtract maxLogit to prevent overflow during Math.exp()
  let maxLogit = -Infinity;
  for (let i = 0; i < logits.length; i++) {
    if (logits[i] > maxLogit) maxLogit = logits[i];
  }

  const exps = new Float32Array(logits.length);
  let sumExps = 0;
  for (let i = 0; i < logits.length; i++) {
    const val = Math.exp((logits[i] - maxLogit) / temperature);
    exps[i] = val;
    sumExps += val;
  }

  // 3. Multinomial Sampling (Cumulative Distribution)
  let r = Math.random() * sumExps;
  for (let i = 0; i < logits.length; i++) {
    r -= exps[i];
    if (r <= 0) return i;
  }

  // Fallback (should rarely reach here due to floating point precision)
  return 0;
}

// ============================================================================
// WORKER STATE
// ============================================================================

// /**
//  * Current loaded model instance.
//  * The TextGenerationPipeline provides both generation and tokenization APIs.
//  */
// let currentModel: TextGenerationPipeline | null = null;

// /** Currently loaded model identifier (e.g., 'Xenova/gpt2') */
// let currentModelId: ModelId | null = null;

// /** Current worker state for external status queries */
// let currentStatus: ModelStatus = 'idle';

let tokenizer: PreTrainedTokenizer | null = null;
let model: PreTrainedModel | null = null;
let currentModelId: ModelId | null = null;
let currentStatus: ModelStatus = "idle";

// ============================================================================
// WORKER API IMPLEMENTATION
// ============================================================================

/**
 * The worker API implementation.
 * All methods are exposed to the main thread via Comlink.
 */
const workerAPI: ModelWorkerAPI = {
  /**
   * Load a model by ID.
   *
   * @param modelId - The Hugging Face model ID (e.g., 'Xenova/gpt2')
   * @param onProgress - Optional callback for loading progress
   */
  async loadModel(
    modelId: ModelId,
    onProgress?: (progress: LoadProgress) => void,
  ): Promise<void> {
    if (model && currentModelId === modelId) {
      console.log(`Model ${modelId} already loaded`);
      return;
    }

    try {
      currentStatus = "loading";

      console.log(`Loading raw model: ${modelId} (Full Precision)`);

      // load tokenizer
      tokenizer = await AutoTokenizer.from_pretrained(modelId);

      // load model (GPT2LMHeadModel)
      // we load the actual model class, not a pipeline wrapper
      model = await GPT2LMHeadModel.from_pretrained(modelId, {
        dtype: "fp32", // full precision for accurate gradients/analysis
        device: "wasm",
        progress_callback: (progress) => {
          if (onProgress) {
            // transformers.js v3 types ProgressInfo as a discriminated union:
            // only the 'progress' variant carries progress/loaded/total, and
            // 'ready' carries no file. Narrow with `in` rather than casting to
            // any, so a future variant that drops a field fails the build here
            // instead of silently emitting undefined bytes to the UI.
            const hasBytes = "progress" in progress;
            onProgress({
              status: toLoadStatus(progress.status),
              file: "file" in progress ? progress.file : undefined,
              progress: hasBytes ? progress.progress : undefined,
              loaded: hasBytes ? progress.loaded : undefined,
              total: hasBytes ? progress.total : undefined,
            });
          }
        },
      });

      currentModelId = modelId;
      currentStatus = "ready";
      console.log(`Model ${modelId} loaded for interpretability`);
    } catch (error) {
      currentStatus = "error";
      console.error("Failed to load model:", error);
      throw error;
    }
  },

  /**
   * Unload the current model to free memory.
   */
  async unloadModel(): Promise<void> {
    if (model) {
      // manual cleanup but garbage collector should handel most of this
      model.dispose();
      model = null;
    }
    tokenizer = null;
    currentModelId = null;
    currentStatus = "idle";
    console.log("Model unloaded");
  },

  /**
   * Get the current model status.
   */
  async getStatus(): Promise<{ status: ModelStatus; modelId: ModelId | null }> {
    return {
      status: currentStatus,
      modelId: currentModelId,
    };
  },

  /**
   * Tokenize text without generation.
   *
   * @param text - The text to tokenize
   * @returns Tokens, token IDs, and attention mask
   */
  async tokenize(text: string): Promise<TokenizationResult> {
    if (!tokenizer) throw new Error("Model not loaded. Call LoadModel first");

    // Tokenize the input (tokensizer returns bigints in transformers v3)
    const encoded = await tokenizer(text, {
      return_tensors: "pt",
      padding: false,
      truncation: false,
    });

    // need to convert bigint IDs to number IDs
    // const tensorData = encoded.input_ids.data;
    // const tokenIds: number[] = Array.from(tensorData).map((x) => Number(x));
    // console.log('Token IDs:', tokenIds);
    // console.log('Raw Tensor Data:', tensorData);
    const inputIdsTensor = encoded.input_ids;
    const tokenIds: number[] = Array.from(
      inputIdsTensor.data as BigInt64Array,
    ).map(Number);

    const tokens = tokenIds.map((id) => tokenizer!.decode([id]));
    console.log("Tokens:", tokens);

    return {
      tokens,
      tokenIds,
      attentionMask: Array.from(
        encoded.attention_mask.data as BigInt64Array,
      ).map(Number),
    };
  },

  /**
   * Generate text with optional internal state extraction.
   *
   * @param prompt - The input prompt
   * @param options - Generation options
   * @returns Generated text and optionally hidden states/attentions
   *
   * RESEARCHER NOTE: The hidden states and attentions are extracted here.
   * Shape of hidden_states[layer]: [batch, seq_len, hidden_dim]
   * Shape of attentions[layer]: [batch, num_heads, seq_len, seq_len]
   */
  //   async generate(
  //     prompt: string,
  //     options: GenerateOptions = {}
  //   ): Promise<GenerationResult> {
  //     if (!model || !tokenizer) throw new Error('Model not loaded.');

  //     const {
  //       maxNewTokens = 10,
  //       temperature = 1.0,
  //       outputHiddenStates = true,
  //       outputAttentions = true,
  //     } = options;

  //     const inputs = await tokenizer(prompt, { return_tensors: 'pt' });

  //     // running inference here...
  //     // We use return_dict_in_generate to get the full telemetry object
  //     const output = await model.generate({
  //       ...inputs,
  //       max_new_tokens: maxNewTokens,
  //       temperature,
  //       do_sample: temperature > 0,
  //       return_dict_in_generate: true, // this forces a return object instead of just tokens
  //       output_attentions: outputAttentions,
  //       output_hidden_states: outputHiddenStates,
  //     });

  //     const generatedIds = output.sequences; // unsure that sequences is present in ModelOutput
  //     const generatedText = tokenizer.decode(generatedIds[0], { skip_special_tokens: true });
  //     console.log('generatedText:', generatedText);

  //     // IMPORTANT: rudimentary telemetry extraction (will need to adapt this for future analysis)
  //     // NOTE: this extracts data for the generated tokens.
  //     // Structure: output.attentions[token_index][layer_index] -> Tensor

  //     let extractedAttentions: any = null;
  //     let extractedHiddenStates: any = null;

  //     console.log('[Worker] Extracting internal model states for analysis');
  //     console.log('Full output class:', output);
  //     console.log('Output keys:', Object.keys(output));
  //     console.log('Attentions:', output.attentions);
  //     console.log('Hidden States:', output.hidden_states);

  //     if (outputAttentions && output.attentions) {
  //       // example extraction logic: extract attention from the last generated token, last layer
  //       // in the real app, we would flatten and transfer these buffers
  //       console.log(`[Worker] Captured ${output.attentions.length} steps of attention`);
  //       extractedAttentions = {
  //         layers: output.attentions[0].length,
  //         steps: output.attentions.length,
  //         // add more extraction logic here
  //         info: "Raw tensors held in worker memory - see console logs"
  //       };
  //     }

  //     return {
  //       text: generatedText,
  //       tokens: [],
  //       tokenIds: Array.from(generatedIds[0].data as BigInt64Array).map(Number),
  //       attentions: extractedAttentions,
  //       hiddenStates: extractedHiddenStates, // placeholder
  //     };
  //   },
  // };

  async generate(
    prompt: string,
    options: GenerateOptions = {},
  ): Promise<GenerationResult> {
    if (!model || !tokenizer) throw new Error("Model not loaded.");

    const {
      maxNewTokens = 10,
      temperature = 0.7,
      outputHiddenStates = true,
      outputAttentions = true,
    } = options;

    // Tokenize input
    const inputs = await tokenizer(prompt, { return_tensors: "pt" });

    // let currentTokenIds = inputs.input_ids; // Tensor of shape [1, seq_len]
    // Convert BigInt64Array to standard arrays for easy manipulation in the loop
    const currentInputIds = Array.from(
      inputs.input_ids.data as BigInt64Array,
    ).map(Number);
    const currentAttentionMask = Array.from(
      inputs.attention_mask.data as BigInt64Array,
    ).map(Number);

    // telemetry storage - these will hold the actual tensor data for analysis
    const collectedAttentions: {
      data: Float32Array;
      shape: number[];
      dtype: "float32";
      step: number;
      layer: number;
    }[] = [];
    const collectedHiddenStates: {
      data: Float32Array;
      shape: number[];
      dtype: "float32";
      step: number;
      layer: number;
    }[] = [];
    const newTokens: number[] = [];

    console.log("[Worker] Starting Manual Autoregressive Loop...");

    for (let i = 0; i < maxNewTokens; i++) {
      // Forward pass
      // We will specifically request telemetry for this specific pass
      // Re-create Tensors for this step (Transformers.js expects BigInt64Array for 'int64')
      const inputTensor = new Tensor(
        "int64",
        BigInt64Array.from(currentInputIds.map(BigInt)),
        [1, currentInputIds.length],
      );

      const maskTensor = new Tensor(
        "int64",
        BigInt64Array.from(currentAttentionMask.map(BigInt)),
        [1, currentAttentionMask.length],
      );

      const output = await model(
        {
          input_ids: inputTensor,
          attention_mask: maskTensor,
        },
        {
          output_attentions: outputAttentions,
          output_hidden_states: outputHiddenStates,
          return_dict: true,
        },
      );

      console.log("[DEBUG] Current attention mask:", currentAttentionMask);
      console.log("[DEBUG] Output attentions:", output.attentions);
      console.log("[DEBUG] Output hidden states:", output.hidden_states);
      console.log("[DEBUG] Output logits:", output.logits);

      // extraction - pulling actual tensor data, not just metadata
      // output.attentions is array of tensors: [layer_0, layer_1, ..., layer_11]
      // each tensor shape: [batch, num_heads, seq, seq]
      if (outputAttentions && output.attentions) {
        for (let layer = 0; layer < output.attentions.length; layer++) {
          const tensor = output.attentions[layer];
          // convert to Float32Array so we can actually use it for analysis
          collectedAttentions.push({
            data: new Float32Array(tensor.data as Float32Array),
            shape: tensor.dims,
            dtype: "float32" as const,
            step: i,
            layer,
          });
        }
      }

      // same thing for hidden states
      // shape: [batch, seq, 768] for gpt2
      if (outputHiddenStates && output.hidden_states) {
        for (let layer = 0; layer < output.hidden_states.length; layer++) {
          const tensor = output.hidden_states[layer];
          collectedHiddenStates.push({
            data: new Float32Array(tensor.data as Float32Array),
            shape: tensor.dims,
            dtype: "float32" as const,
            step: i,
            layer,
          });
        }
      }

      // greedy decoding: selecting next token
      // Logits shape: [batch, seq_len, vocab_size]
      const logits = output.logits;

      // grabbing logits for the last toke, need to handle the tensor data manually
      // batch dim is always 1 here (single-prompt worker), so it's skipped.
      const [, seqLen, vocabSize] = logits.dims;
      const data = logits.data as Float32Array; // assuming fp32

      // calc offset for last token vocab distribution
      const lastIdx = (seqLen - 1) * vocabSize;
      const lastLogits = data.slice(lastIdx, lastIdx + vocabSize);

      // using sample helper here to handle temperature and sampling
      const nextTokenId = sampleToken(lastLogits, temperature);

      // update for next iteration
      newTokens.push(nextTokenId);

      // append new token to input (re create tensor)
      // NOTE: In production, use KV-caching (past_key_values) for speed.
      // This method (re-running full context) is slower but easier to debug for interpretability.
      currentInputIds.push(nextTokenId);
      currentAttentionMask.push(1); // assume all tokens are valid

      console.log(
        `[Worker] Generated token ${i + 1}/${maxNewTokens}: ID ${nextTokenId}`,
      );
      // Optional: Early stop on EOS token (50256 for GPT-2)
      if (nextTokenId === 50256) break;
    }

    // Decode generated token IDs to text
    const generatedText = tokenizer.decode(newTokens, {
      skip_special_tokens: true,
    });
    console.log(
      `[Worker] Loop finished. Captured ${collectedAttentions.length} attention steps.`,
    );

    // Decode each token ID individually so visualizations have labels
    // currentInputIds contains the full context: prompt tokens + generated tokens
    const allTokens = currentInputIds.map((id) =>
      tokenizer!.decode([id], { skip_special_tokens: false }),
    );

    return {
      text: generatedText,
      tokens: allTokens,
      tokenIds: currentInputIds,
      newTokenCount: newTokens.length,
      attentions:
        collectedAttentions.length > 0 ? collectedAttentions : undefined,
      hiddenStates:
        collectedHiddenStates.length > 0 ? collectedHiddenStates : undefined,
    };
  },
};

// ============================================================================
// TEST UTILITIES (only used in test environment)
// ============================================================================

const testAPI = {
  _setPipelineFactory: setPipelineFactory,
  _resetPipelineFactory: resetPipelineFactory,
  _getPipelineFactory: getPipelineFactory,
};

// Expose the API via Comlink (includes test utilities)
Comlink.expose({ ...workerAPI, ...testAPI });

// Type export for the main thread
export type { ModelWorkerAPI };
export type TestAPI = typeof testAPI;
