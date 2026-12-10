// Copyright 2026 Aninda Ray (ORCID: 0009-0007-3029-8265)
// SPDX-License-Identifier: Apache-2.0
//
// Type declarations for src/engine.mjs. Hand-written against the implementation, not generated: the
// module is plain ESM with JSDoc, and these types are the checkable form of the API reference in
// docs/INTEGRATE.md. If the two disagree, engine.mjs is right and this file is a bug.
//
// `ort` and `tok` are injected rather than imported, so the engine runs in Node, on a browser main
// thread or in a Worker, against whichever onnxruntime-web bundle the caller loaded. They are typed
// structurally here, by the members the engine actually touches, so that no dependency on
// onnxruntime-web's or @huggingface/tokenizers' own types is created. Passing the real modules
// satisfies these.

/** The onnxruntime-web namespace, reduced to what the engine uses. */
export interface OrtLike {
  InferenceSession: { create(model: Uint8Array | string, opts?: unknown): Promise<unknown> };
  Tensor: new (type: string, data: ArrayBufferView, dims: readonly number[]) => unknown;
  env: unknown;
}

/** A @huggingface/tokenizers Tokenizer, reduced to what the engine uses. */
export interface TokenizerLike {
  encode(text: string, opts?: { add_special_tokens?: boolean }): { ids: ArrayLike<number> };
  decode(ids: readonly number[]): string;
  token_to_id(token: string): number | null | undefined;
}

/** Key into RECOMMENDED_SAMPLING, and what `chatFormat` recognised from the tokenizer's special tokens. */
export type Family = 'qwen2.5' | 'qwen3' | 'qwen3.5' | 'llama3' | 'gemma3' | 'lfm3' | 'aion';

/** `temperature: 0` is greedy. Omitted fields take the GREEDY value, not the model card's. */
export interface Sampling {
  temperature?: number;
  topK?: number;
  topP?: number;
  presencePenalty?: number;
  /** Makes a sampled run repeatable. Undefined draws from Math.random. */
  seed?: number;
}

/** As much of config.json as the engine reads. Anything else on it is ignored, so pass the whole file. */
export interface ModelConfig {
  /** A Qwen3.5 config from the multimodal repo nests the text model here; the engine unwraps it. */
  text_config?: ModelConfig;
  num_hidden_layers?: number;
  head_dim?: number;
  hidden_size?: number;
  num_attention_heads?: number;
  /** Per-layer kinds, e.g. 'full_attention' | 'sliding_attention' | 'linear_attention' | 'conv'. */
  layer_types?: string[];
  rope_theta?: number;
  rope_scaling?: Record<string, unknown> | null;
  /** Flat, or keyed by layer type (Gemma 3, LFM3, Aion). */
  rope_parameters?: Record<string, unknown> | null;
  partial_rotary_factor?: number;
  [key: string]: unknown;
}

// ---------------------------------------------------------------- heap measurement

/** Memories collected by hookWasmMemory's hooks. */
export const wasmMems: WebAssembly.Memory[];

/**
 * Wrap WebAssembly.Memory and instantiate* so allocated memories can be found.
 * **Call before the runtime loads** -- it cannot see memories created earlier.
 */
export function hookWasmMemory(): void;

/** Largest WASM heap seen, in MiB. `0` when hookWasmMemory was never called, which is the usual cause. */
export function heapMB(): number;

// ---------------------------------------------------------------- context and cache

/** KV bytes per token of context, for sizing a budget before a session exists. Defaults to Qwen2.5's shape. */
export function kvBytesPerToken(nLayers?: number, kvHeads?: number, headDim?: number): number;

/** `kvBytesPerToken()` at Qwen2.5's shape (57,344). Kept for existing callers; prefer the function. */
export const KV_BYTES_PER_TOKEN: number;

/** 4096. A budget rather than a model limit: raise it knowingly, since KV cost scales with it. */
export const DEFAULT_MAX_CONTEXT: number;

/**
 * The cache tensor names a session expects. Pass config.json's `layer_types` so linear-attention layers
 * get `past_conv.N` / `past_recurrent.N`; without it every layer is treated as full attention.
 */
export function cacheNames(numLayers?: number, layerTypes?: string[] | null): string[];

/** Per-layer RoPE inverse frequencies, or the reason trimming cannot be done for this model. */
export type RopeTables = { inv: Float64Array[]; reason?: undefined }
                       | { reason: string; inv?: undefined };

/**
 * Per-layer RoPE inverse frequencies for re-rotating a trimmed KV cache. Handles the flat
 * rope_theta / rope_scaling form and the nested rope_parameters keyed by layer type, with the `default`
 * and `llama3` frequency schedules. Anything else -- YaRN, partial rotary -- returns `{ reason }` rather
 * than an approximation, because a wrong rotation does not fail: it quietly scrambles every retained key.
 *
 * This is the extension point for a new RoPE variant. Return `{ inv }` with one Float64Array of
 * `headDim / 2` frequencies per layer, and verify it with `bench/kv_trim.mjs <model> --rotation`, which
 * compares re-rotated layer-0 keys against a fresh prefill of the retained tokens.
 */
export function ropeTables(cfg: ModelConfig, numLayers: number, headDim: number,
                          fallbackTheta?: number): RopeTables;

// ---------------------------------------------------------------- prompting and sampling

/** Frozen greedy settings: temperature 0, topK 20, topP 1, presencePenalty 0. */
export const GREEDY: Readonly<Sampling>;

/**
 * The model cards' own settings per family, split thinking / instruct. Qwen3's card warns that greedy
 * decoding in thinking mode can produce endless repetition, so prefer this over GREEDY there.
 */
export const RECOMMENDED_SAMPLING: Readonly<Record<Family, {
  thinking: Readonly<Sampling>;
  instruct: Readonly<Sampling>;
}>>;

/** One turn's worth of chat format, as the model's own template renders it. */
export interface ChatFormat {
  family: Family;
  /** Opens the conversation (BOS, the system block). Emitted once. */
  start: string;
  /** One user turn; `first` is true for the opening turn. */
  user(u: string, first?: boolean): string;
  /** The assistant header the model continues from, with the empty or open think block. */
  open: string;
  /** The token that closes an assistant turn, and the text the template puts after it. */
  end: string;
  after: string;
  /** Token strings that end a reply. */
  eos: string[];
  /** [open, close] think tokens when the model reasons in a block, else null. */
  think: [string, string] | null;
}

/**
 * The chat format a tokenizer speaks. The family is recognised by special tokens rather than by
 * config.json's model_type, because some exports mislabel it (Aion's WebGPU export calls itself qwen3).
 * `date` fills templates that print one (Llama 3.2, Aion): a Date or a 'YYYY-MM-DD' string.
 */
export function chatFormat(tok: TokenizerLike, opts?: {
  config?: ModelConfig | null;
  hybrid?: boolean;
  system?: string;
  thinking?: boolean;
  date?: Date | string;
}): ChatFormat;

/** A token picker for one generation. `note` records a pick so the presence penalty can see it. */
export interface Picker {
  pick(logits: Float32Array | ArrayLike<number>): number;
  note(id: number): void;
}

/**
 * Build a token picker from a sampling config. Top-k selection is one pass with a small sorted buffer,
 * so topK is capped at 256 even when only top-p was asked for.
 */
export function makePicker(s?: Sampling): Picker;

// ---------------------------------------------------------------- the engine

export interface CreateEngineOptions {
  /** model.onnx bytes, or a path for ORT to stream. */
  model: Uint8Array | string;
  /**
   * The external weights: bytes, Blob or path of a single model.onnx_data, or one {path, data} entry
   * per file when the weights are sharded. Pass a path above 2 GiB -- Node cannot readFileSync past it.
   */
  data: Uint8Array | Blob | string | Array<{ path: string; data: Uint8Array | Blob | string }>;
  /** 'wasm' is the CPU path that the custom kernel serves; 'webgpu' is the GPU path. */
  ep: 'wasm' | 'webgpu';
  /** Keep the cache in device memory under WebGPU. Ignored on 'wasm'. */
  kvOnGpu?: boolean;
  /** Return the full logit vector per step. Needed to diff against a reference; costs a copy per token. */
  keepLogits?: boolean;
  maxContext?: number;
  /** 'auto' reads the dtype off the session, so one engine serves an fp32 and an fp16 export. */
  kvDtype?: 'auto' | 'float32' | 'float16';
  /** Only for callers passing no config; config.json's num_hidden_layers wins when present. */
  numLayers?: number;
  config?: ModelConfig | null;
  /** Trim the KV cache instead of refusing to continue past maxContext. */
  autoTrim?: boolean;
  sinkTokens?: number;
  recentTokens?: number;
  trimAt?: number;
  ropeTheta?: number;
  system?: string;
  thinking?: boolean;
  sampling?: Sampling;
  date?: Date | string;
}

export interface StepResult {
  next: number;
  /** The full distribution for this step, or null unless keepLogits was set. */
  logits: number[] | null;
}

export interface GenerateResult {
  tokens: number[];
  firstLogits: number[] | null;
  /** The reply stopped at the context ceiling rather than finishing. */
  truncated: boolean;
  prefillMs: number;
  decodeMs: number;
}

export interface TurnResult {
  text: string;
  /** The reasoning block, or '' when the model does not reason or thinking is off. */
  thinking: string;
  promptTokens: number;
  genTokens: number;
  /** Why the turn ended: the model finished, the reply budget ran out, or the context did. */
  stopped: 'eos' | 'length' | 'context';
  truncated: boolean;
  prefillMs: number;
  ms: number;
  ctx: number;
  tokPerS: number;
}

export interface Engine {
  // ---- generation
  /** One forward pass over `ids`, appending to the cache. `pick` defaults to argmax. */
  step(ids: readonly number[], pick?: (logits: Float32Array) => number): Promise<StepResult>;
  /** Decode up to `maxNew` tokens. `opts.sampling` overrides the engine's setting for this call. */
  generate(ids: readonly number[], maxNew: number, onTok?: (id: number) => void,
           opts?: { sampling?: Sampling; reserve?: number }): Promise<GenerateResult>;
  /**
   * One user turn, including closing the assistant turn in the cache. Throws with `code:
   * 'CONTEXT_FULL'` when the prompt cannot fit and the cache does not trim itself.
   */
  chatTurn(user: string, maxNew: number, onTok?: (id: number) => void,
           opts?: { sampling?: Sampling }): Promise<TurnResult>;
  /** Clear the cache and start a new conversation. */
  reset(): void;

  // ---- tokens and prompts
  decode(ids: readonly number[]): string;
  /** Split generated ids into reasoning and answer. Safe to call on a partial turn while streaming. */
  splitReply(ids: readonly number[]): { text: string; thinking: string };
  /** The prompt ids for one user turn; `first` opens the conversation. */
  turnIds(user: string, first?: boolean): number[];
  /** The ids that close an assistant turn ending in `last`. */
  closeIds(last: number): number[];
  /** Token ids that end a reply. */
  readonly eos: number[];

  // ---- context and cache
  /**
   * Drop the middle of the KV cache, keeping `sink` entries from the front and `recent` from the back,
   * re-rotating the retained keys. Returns the number of entries dropped, 0 if the window already covers
   * the cache. Throws when `canTrim` is false, or when the cache is not float32.
   */
  trimKV(opts?: { sink?: number; recent?: number }): Promise<number>;
  /** False when this model cannot trim; `trimBlocked` then says why, and reset() is the only way on. */
  readonly canTrim: boolean;
  readonly trimBlocked: string | null;
  /** Entries held in the cache. Equals `ctx`, since a trim renumbers positions. */
  readonly cacheLen: number;
  /** The renumbered position counter. */
  readonly ctx: number;
  readonly maxContext: number;
  /** What the cache costs now, including a hybrid's fixed recurrent state. */
  readonly kvMB: number;
  /** This model's real cost per token of context, from the session's own shapes. */
  readonly kvBytesPerToken: number;
  /** One cache tensor by input name, e.g. 'past_key_values.0.key'. For tests that inspect the cache. */
  cacheTensor(name: string): { dims: number[]; type: string; location?: string; data?: ArrayBufferView } | undefined;

  // ---- what this model is
  readonly layers: number;
  /** True when some layers carry a fixed-size state instead of a KV cache. Does not imply !canTrim. */
  readonly hybrid: boolean;
  readonly kvDtype: 'float32' | 'float16' | string;
  readonly family: Family;
  /** Whether this engine is actually reasoning: the model supports it and it was asked for. */
  readonly thinking: boolean;
  /** This model and mode's card settings. Applying them is the caller's choice. */
  readonly recommendedSampling: Readonly<Sampling>;
  readonly loadMs: number;

  // ---- lifecycle
  /** Settings for subsequent calls that pass none. Assigning null restores GREEDY. */
  sampling: Sampling;
  /**
   * Release the session. Each one owns 1.15-2.2 GB inside a 4 GiB address space, so two live sessions is
   * tight and three throws std::bad_alloc. When switching models, dispose before creating.
   */
  dispose(): Promise<void>;
}

/** Build a decode engine over an ORT session. See docs/INTEGRATE.md for the options in full. */
export function createEngine(ort: OrtLike, tok: TokenizerLike,
                             opts: CreateEngineOptions): Promise<Engine>;
