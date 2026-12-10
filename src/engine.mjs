// Copyright 2026 Aninda Ray (ORCID: 0009-0007-3029-8265)
// SPDX-License-Identifier: Apache-2.0
//
// Minimal decode engine for small language models over onnxruntime-web (Node, browser main thread, or
// Worker). Greedy or sampled decode, persistent cache across turns, cache kept on GPU for the webgpu EP.
// Serves attention-only models (Qwen2.5, Qwen3, Llama 3.2, Gemma 3, Aion: a KV cache per layer) and
// hybrids that carry a fixed-size state beside it (Qwen3.5: Gated DeltaNet conv + recurrent state;
// LFM3: short-convolution state). Everything model-specific -- which cache tensors exist, their shapes and
// dtype, the chat format and its special tokens, the RoPE layout -- is read from the session, the
// tokenizer and config.json rather than assumed.
export const wasmMems = [];
export function hookWasmMemory() {
  const add = m => { if (m instanceof WebAssembly.Memory && !wasmMems.includes(m)) wasmMems.push(m); };
  const OrigMem = WebAssembly.Memory;
  WebAssembly.Memory = function (d) { const m = new OrigMem(d); add(m); return m; };
  WebAssembly.Memory.prototype = OrigMem.prototype;
  for (const fn of ['instantiate', 'instantiateStreaming']) {
    const orig = WebAssembly[fn]; if (!orig) continue;
    WebAssembly[fn] = async (...a) => { const r = await orig(...a); const ex = (r.instance || r).exports; for (const k in ex) add(ex[k]); return r; };
  }
}
export const heapMB = () => Math.round(Math.max(0, ...wasmMems.map(m => m.buffer.byteLength)) / 2 ** 20);

const L = 28, KVH = 2, HD = 128;
// Qwen2.5's chat template opens with this system prompt when none is given; Qwen3 and Qwen3.5 templates
// have no default, so it is only used for tokenizers without a <think> token.
const QWEN25_SYS = 'You are Qwen, created by Alibaba Cloud. You are a helpful assistant.';

// Bytes of KV cache per token of context for an attention-only model with Qwen2.5's KV shape:
// layers x (key + value) x 2 heads x 128 dims x fp32. 56 KB at 28 layers, 72 KB at 36. Kept for callers
// that want a figure before a session exists; a live engine reports its own, from the real shapes.
export const kvBytesPerToken = (nLayers = L, kvHeads = KVH, headDim = HD) => nLayers * 2 * kvHeads * headDim * 4;
export const KV_BYTES_PER_TOKEN = kvBytesPerToken(L);   // 57,344, kept for existing callers

// Qwen2.5 allows 32,768 tokens, but the cache alone would be 1.8 GB there. On the WASM CPU path that sits
// on top of ~1.15 GB of weights inside a 4 GiB address space; on WebGPU it competes for device memory.
// 4,096 tokens costs 224 MB, which both paths carry comfortably. Callers can raise it knowingly.
export const DEFAULT_MAX_CONTEXT = 4096;

/**
 * The cache tensors a model takes and returns, named the way onnx-community / onnxruntime-genai exports
 * name them:
 *   full attention   past_key_values.N.key / .value   ->  present.N.key / .value   (grows per token)
 *   linear attention past_conv.N, past_recurrent.N    ->  present_conv.N, present_recurrent.N (fixed size)
 * `layerTypes` is config.json's layer_types (Qwen3.5); without it every layer is full attention.
 */
export function cacheNames(numLayers = L, layerTypes = null) {
  const names = [];
  for (let i = 0; i < numLayers; i++) {
    if (layerTypes?.[i] === 'linear_attention') names.push(`past_conv.${i}`, `past_recurrent.${i}`);
    else names.push(`past_key_values.${i}.key`, `past_key_values.${i}.value`);
  }
  return names;
}
const presentName = nm => nm.replace(/^past_key_values\./, 'present.').replace(/^past_/, 'present_');
const isKV = nm => /^past_key_values\.\d+\.(key|value)$/.test(nm);

/**
 * Decoding settings. `temperature: 0` is greedy, which is the default and what every reference check uses.
 * Otherwise: presence penalty over the tokens generated so far this turn, then temperature, top-k and
 * top-p (nucleus) over the surviving candidates. `seed` makes a sampled run repeatable.
 */
export const GREEDY = Object.freeze({ temperature: 0, topK: 20, topP: 1, presencePenalty: 0, seed: undefined });

/**
 * The model cards' recommended settings. Qwen3's card is explicit that greedy decoding in thinking mode
 * "can lead to performance degradation and endless repetitions"; Qwen3.5's adds a presence penalty to
 * both modes. Qwen2.5 has no thinking mode and is served greedy.
 */
export const RECOMMENDED_SAMPLING = Object.freeze({
  'qwen3.5': { thinking: { temperature: 1.0, topP: 0.95, topK: 20, presencePenalty: 1.5 },
               instruct: { temperature: 1.0, topP: 1.0, topK: 20, presencePenalty: 2.0 } },
  qwen3: { thinking: { temperature: 0.6, topP: 0.95, topK: 20, presencePenalty: 0 },
           instruct: { temperature: 0.7, topP: 0.8, topK: 20, presencePenalty: 0 } },
  'qwen2.5': { thinking: GREEDY, instruct: GREEDY },
  // generation_config.json of each export. Llama sets no top-k, so the picker's cap of 256 applies.
  llama3: { thinking: GREEDY, instruct: { temperature: 0.6, topP: 0.9, topK: 0, presencePenalty: 0 } },
  gemma3: { thinking: GREEDY, instruct: { temperature: 1.0, topP: 0.95, topK: 64, presencePenalty: 0 } },
  // The LFM3 card's example settings. It also uses repetition_penalty 1.1, which this sampler does not have.
  lfm3: { thinking: { temperature: 0.6, topP: 0.95, topK: 50, presencePenalty: 0 },
          instruct: { temperature: 0.1, topP: 1.0, topK: 50, presencePenalty: 0 } },
  // Aion's card gives no sampling advice and its genai_config.json decodes greedily (top_k 1).
  aion: { thinking: GREEDY, instruct: GREEDY },
});

const pad2 = n => String(n).padStart(2, '0');
const MONTHS = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'];

/**
 * The chat format a tokenizer speaks, written out from each model's own chat_template for the cases this
 * engine uses: an optional system prompt, alternating user and assistant turns, and thinking on or off.
 * bench/native_ref.py writes the same strings and checks them against the real template with jinja2, and
 * bench/check_ref.mjs checks that this function reproduces the reference's prompts token for token.
 *
 * The family is recognised by its special tokens, not by config.json's model_type: the Aion WebGPU export
 * calls itself qwen3 there. Returns
 *   family     key into RECOMMENDED_SAMPLING
 *   start      text that opens the conversation (BOS, the system block), once
 *   user(u, first)  one user turn; `first` is true for the opening turn
 *   open       the assistant header the model continues from (with the empty or open think block)
 *   end, after the token that closes an assistant turn, and the text the template puts after it
 *   eos        token strings that end a reply
 *   think      [open, close] think tokens when the model reasons in a block, else null
 * `date` fills templates that print one (Llama 3.2, Aion); a Date or a 'YYYY-MM-DD' string.
 */
export function chatFormat(tok, { config = null, hybrid = false, system, thinking = false, date } = {}) {
  const has = s => tok.token_to_id(s) != null;
  const cfg = config?.text_config ?? config ?? {};
  const d = date instanceof Date ? date : date ? new Date(`${date}T12:00:00Z`) : new Date();
  const ymd = `${d.getUTCFullYear()}-${pad2(d.getUTCMonth() + 1)}-${pad2(d.getUTCDate())}`;
  const sys = system ?? '';
  if (has('<|start_header_id|>')) {
    return { family: 'llama3', think: null, end: '<|eot_id|>', after: '', eos: ['<|eot_id|>', '<|end_of_text|>', '<|eom_id|>'],
      start: '<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\nCutting Knowledge Date: December 2023\n' +
             `Today Date: ${pad2(d.getUTCDate())} ${MONTHS[d.getUTCMonth()]} ${d.getUTCFullYear()}\n\n${sys.trim()}<|eot_id|>`,
      user: u => `<|start_header_id|>user<|end_header_id|>\n\n${u.trim()}<|eot_id|>`,
      open: '<|start_header_id|>assistant<|end_header_id|>\n\n' };
  }
  if (has('<start_of_turn>')) {
    // Gemma has no system role: the template folds a system prompt into the first user turn.
    return { family: 'gemma3', think: null, end: '<end_of_turn>', after: '\n', eos: ['<end_of_turn>', '<eos>'], start: '<bos>',
      user: (u, first) => `<start_of_turn>user\n${first && sys ? sys + '\n\n' : ''}${u.trim()}<end_of_turn>\n`,
      open: '<start_of_turn>model\n' };
  }
  if (has('<|assistant|>') && has('<|end|>') && has('<|system|>')) {
    return { family: 'aion', think: null, end: '<|end|>', after: '', eos: ['<|end|>', '<|endoftext|>'],
      start: '<|system|>You are Aion Instruct, a large language model trained by Microsoft.\nKnowledge cutoff: 2025-12\n' +
             `Current date: ${ymd}${sys ? '\n\n' + sys : ''}<|end|>`,
      user: u => `<|user|>${u}<|end|>`, open: '<|assistant|>' };
  }
  if (!has('<|im_end|>')) throw new Error('unrecognised chat format: no Llama 3, Gemma, Aion or ChatML special tokens');
  const think = has('<think>') && has('</think>') ? ['<think>', '</think>'] : null;
  const chatml = { end: '<|im_end|>', after: '\n', eos: ['<|im_end|>', '<|endoftext|>'].filter(has), think,
    user: u => `<|im_start|>user\n${u}<|im_end|>\n` };
  const sysBlock = s => (s ? `<|im_start|>system\n${s}<|im_end|>\n` : '');
  if (String(cfg.model_type ?? '').startsWith('lfm') || has('<|startoftext|>')) {
    // LFM3's template opens with its BOS and closes the think block without newlines.
    return { ...chatml, family: 'lfm3', start: '<|startoftext|>' + sysBlock(sys),
      open: '<|im_start|>assistant\n' + (!think ? '' : thinking ? '<think>' : '<think></think>') };
  }
  // Qwen. Qwen2.5's template opens with a default system prompt when none is given; Qwen3 and Qwen3.5 have
  // none. Linear-attention layers mean Qwen3.5, a <think> token Qwen3.
  return { ...chatml, family: hybrid ? 'qwen3.5' : think ? 'qwen3' : 'qwen2.5', start: sysBlock(system ?? (think ? '' : QWEN25_SYS)),
    open: '<|im_start|>assistant\n' + (!think ? '' : thinking ? '<think>\n' : '<think>\n\n</think>\n\n') };
}

/**
 * Per-layer RoPE inverse frequencies for re-rotating a trimmed KV cache, or a reason it cannot be done.
 * Handles config.json's flat rope_theta / rope_scaling and the nested rope_parameters keyed by layer type
 * (Gemma 3, LFM3, Aion), with the default and llama3 (Llama 3.x) frequency schedules. Anything else --
 * YaRN, partial rotary -- is refused rather than approximated: a wrong rotation does not fail, it quietly
 * scrambles every retained key.
 */
export function ropeTables(cfg, numLayers, headDim, fallbackTheta = 1e6) {
  const types = Array.isArray(cfg.layer_types) ? cfg.layer_types : null;
  const rp = cfg.rope_parameters;
  const out = [];
  for (let i = 0; i < numLayers; i++) {
    const lt = types?.[i] ?? 'full_attention';
    let p = rp && typeof rp === 'object' && rp[lt] && typeof rp[lt] === 'object' ? rp[lt] : rp ?? {};
    if (!rp && cfg.rope_scaling) p = { ...cfg.rope_scaling };
    const theta = p.rope_theta ?? cfg.rope_theta ?? fallbackTheta;
    const type = p.rope_type ?? p.type ?? 'default';
    if ((p.partial_rotary_factor ?? cfg.partial_rotary_factor ?? 1) !== 1) return { reason: `layer ${i} rotates only part of each head` };
    const half = headDim / 2, inv = new Float64Array(half);
    for (let j = 0; j < half; j++) inv[j] = Math.pow(theta, (-2 * j) / headDim);
    if (type === 'llama3') {
      const { factor, low_freq_factor: lo, high_freq_factor: hi, original_max_position_embeddings: orig } = p;
      const loWave = orig / lo, hiWave = orig / hi;
      for (let j = 0; j < half; j++) {
        const wave = 2 * Math.PI / inv[j];
        if (wave > loWave) inv[j] /= factor;
        else if (wave >= hiWave) { const s = (orig / wave - lo) / (hi - lo); inv[j] = (1 - s) * inv[j] / factor + s * inv[j]; }
      }
    } else if (type !== 'default') {
      return { reason: `layer ${i} uses ${type} RoPE scaling` };
    }
    out.push(inv);
  }
  return { inv: out };
}

// mulberry32: small, fast, and good enough to pick tokens from a seeded stream.
function rng(seed) {
  let a = (seed ?? Math.floor(Math.random() * 2 ** 32)) >>> 0;
  return () => { a = (a + 0x6D2B79F5) >>> 0; let t = a; t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61); return ((t ^ (t >>> 14)) >>> 0) / 2 ** 32; };
}

const argmax = lg => { let best = 0; for (let i = 1; i < lg.length; i++) if (lg[i] > lg[best]) best = i; return best; };

/**
 * A token picker for one generation. Top-k selection is a single pass with a small sorted buffer, so a
 * 248k-entry vocabulary costs about as much as the argmax does; the full vocabulary is never sorted.
 * topK is therefore capped (at 256) even when top-p alone is asked for -- the tail beyond it carries no
 * probability mass worth sampling at these temperatures.
 */
export function makePicker(s = GREEDY) {
  const { temperature = 0, topK = 20, topP = 1, presencePenalty = 0, seed } = s;
  const seen = new Set();
  const penalised = presencePenalty ? lg => { for (const id of seen) lg[id] -= presencePenalty; } : null;
  if (!(temperature > 0)) {
    return { pick(lg) { if (penalised && seen.size) { lg = Float32Array.from(lg); penalised(lg); } return argmax(lg); },
             note(id) { seen.add(id); } };
  }
  const K = Math.max(1, Math.min(topK > 0 ? topK : 256, 256)), random = rng(seed);
  return {
    pick(lg) {
      if (penalised && seen.size) { lg = Float32Array.from(lg); penalised(lg); }
      const ids = new Int32Array(K).fill(-1), vals = new Float32Array(K).fill(-Infinity);
      for (let i = 0; i < lg.length; i++) {            // keep the K largest, sorted descending
        const v = lg[i]; if (v <= vals[K - 1]) continue;
        let j = K - 1; while (j > 0 && vals[j - 1] < v) { vals[j] = vals[j - 1]; ids[j] = ids[j - 1]; j--; }
        vals[j] = v; ids[j] = i;
      }
      const p = new Float64Array(K); let sum = 0;
      for (let j = 0; j < K && ids[j] >= 0; j++) { p[j] = Math.exp((vals[j] - vals[0]) / temperature); sum += p[j]; }
      let n = 0, mass = 0;                               // nucleus: smallest prefix reaching topP
      while (n < K && ids[n] >= 0) { mass += p[n] / sum; n++; if (mass >= topP) break; }
      let r = random() * mass * sum;
      for (let j = 0; j < n; j++) { r -= p[j]; if (r <= 0) return ids[j]; }
      return ids[n - 1];
    },
    note(id) { seen.add(id); },
  };
}

export async function createEngine(ort, tok, { model, data, ep, kvOnGpu = false, keepLogits = false,
                                               maxContext = DEFAULT_MAX_CONTEXT, kvDtype = 'auto', numLayers,
                                               config = null, autoTrim = false, sinkTokens = 32, ropeTheta,
                                               system, thinking = false, sampling = GREEDY, date,
                                               recentTokens = Math.floor(DEFAULT_MAX_CONTEXT * 0.75),
                                               trimAt = Math.floor(DEFAULT_MAX_CONTEXT * 0.9) }) {
  // A Qwen3.5 config nests the text model under text_config when it comes from the multimodal repo.
  const cfg = config?.text_config ?? config ?? {};
  // config.json is authoritative when given; numLayers remains for callers that pass no config.
  numLayers = cfg.num_hidden_layers ?? numLayers ?? L;
  ropeTheta ??= cfg.rope_theta ?? cfg.rope_parameters?.rope_theta ?? 1e6;
  const layerTypes = Array.isArray(cfg.layer_types) ? cfg.layer_types : null;

  // preferredOutputLocation has to be set before the session exists, so the cache layout cannot be read
  // off the session first. It comes from numLayers + layer_types instead, and is checked against what the
  // session actually declares once it is up.
  // `data` is either the bytes/Blob/path of a single model.onnx_data, or an array of {path, data}
  // entries when the weights have been sharded into several files.
  const externalData = Array.isArray(data) ? data : [{ path: 'model.onnx_data', data }];
  const opts = { executionProviders: [ep], externalData };
  if (ep === 'webgpu' && kvOnGpu) {
    opts.preferredOutputLocation = Object.fromEntries(
      cacheNames(numLayers, layerTypes).map(nm => [presentName(nm), 'gpu-buffer']));
  }
  const t0 = performance.now();
  const sess = await ort.InferenceSession.create(model, opts);
  const loadMs = performance.now() - t0;

  const inputNames = sess.inputNames || [];
  const outputNames = new Set(sess.outputNames || []);
  const metaList = Array.isArray(sess.inputMetadata) ? sess.inputMetadata
    : Object.entries(sess.inputMetadata || {}).map(([name, m]) => ({ name, ...m }));
  const meta = Object.fromEntries(metaList.filter(m => m?.name).map(m => [m.name, m]));

  // The cache inputs, in the session's own order. Fall back to the configured layout only if this
  // runtime does not list input names.
  const stateNames = inputNames.filter(nm => nm.startsWith('past_'));
  if (!stateNames.length) stateNames.push(...cacheNames(numLayers, layerTypes));
  const kvNames = stateNames.filter(isKV);
  const recurrentNames = stateNames.filter(nm => !isKV(nm));
  const hybrid = recurrentNames.length > 0;
  const layers = new Set(stateNames.map(nm => +nm.match(/\.(\d+)/)?.[1])).size;
  for (const nm of stateNames) {
    if (outputNames.size && !outputNames.has(presentName(nm))) throw new Error(`model takes ${nm} but returns no ${presentName(nm)}`);
  }
  if (layers !== numLayers || (kvOnGpu && ep === 'webgpu' && cacheNames(numLayers, layerTypes).join() !== stateNames.join())) {
    // Only a warning: everything below follows the session, but a mismatch means the GPU-resident cache
    // was configured for the wrong set of outputs, so some of it silently stayed on the CPU.
    console.warn(`configured ${numLayers} layers (${layerTypes ? 'hybrid' : 'attention-only'}) but the model ` +
      `has ${layers}${hybrid ? ' (hybrid)' : ''}; ` +
      (kvOnGpu ? 'some cache outputs were not pinned to the GPU. Pass config (or numLayers) to fix.' : 'pass config to silence this.'));
  }

  // A q4f16 export takes fp16 past_key_values; feeding it fp32 empties fails with a type mismatch.
  // Read the dtype off the session where the runtime exposes it, so one engine serves both.
  const typeOf = nm => { const t = meta[nm]?.type ?? meta[nm]?.dataType; return typeof t === 'string' ? t : 'float32'; };
  const dtype = kvDtype === 'auto' ? typeOf(kvNames[0] ?? stateNames[0]) : kvDtype;
  const arrayFor = t => (t === 'float16' ? Uint16Array : Float32Array);

  // Concrete shape of each cache input for batch 1: the past length starts at 0 for KV, and the
  // recurrent tensors have no sequence axis at all. Without shape metadata, assume Qwen2.5's KV shape.
  const shapeOf = nm => {
    const s = meta[nm]?.shape;
    if (!Array.isArray(s) || !s.length) return isKV(nm) ? [1, KVH, 0, HD] : null;
    return s.map((d, i) => {
      if (typeof d === 'number' && d >= 0) return d;
      if (i === 0) return 1;                                   // batch
      if (isKV(nm) && i === 2) return 0;                       // past_sequence_length
      // onnxruntime-genai WebGPU exports (Aion) leave the head size symbolic; config.json has it.
      if (isKV(nm) && i === 3 && (cfg.head_dim || cfg.hidden_size)) return cfg.head_dim ?? cfg.hidden_size / cfg.num_attention_heads;
      throw new Error(`${nm}: cannot resolve symbolic dimension ${d} at axis ${i}`);
    });
  };
  const shapes = Object.fromEntries(stateNames.map(nm => [nm, shapeOf(nm)]));
  if (recurrentNames.some(nm => !shapes[nm])) throw new Error('this runtime exposes no input shapes; a hybrid model needs them');
  const bytesOf = nm => (typeOf(nm) === 'float16' ? 2 : 4);
  // What one more token of context costs (KV only), and what the fixed recurrent state costs.
  const kvPerToken = kvNames.reduce((n, nm) => n + shapes[nm][1] * shapes[nm][3] * bytesOf(nm), 0);
  const stateBytes = recurrentNames.reduce((n, nm) => n + shapes[nm].reduce((a, b) => a * b, 1) * bytesOf(nm), 0);

  // onnxruntime-genai style exports (GroupQueryAttention) take no position_ids at all -- GQA derives
  // position from the mask and the cache length internally. Feeding an input the model does not declare is
  // an error, so ask the session what it wants rather than assuming one shape. Same for
  // num_logits_to_keep (Qwen3.5): asking for only the last row skips the lm_head over the whole prompt,
  // which for a 248k vocabulary is most of the cost of a long prefill.
  const wantsPositionIds = inputNames.includes('position_ids');
  const wantsLogitsToKeep = inputNames.includes('num_logits_to_keep');

  // The chat format and its special tokens come from the tokenizer (see chatFormat). Prompts are encoded
  // without the tokenizer's own special tokens: the format writes BOS itself where the template does, and
  // Llama's and Gemma's tokenizers would otherwise prepend a second one to every turn.
  const enc = s => Array.from(tok.encode(s, { add_special_tokens: false }).ids);
  const fmt = chatFormat(tok, { config, hybrid, system, thinking, date });
  const idOf = s => tok.token_to_id(s);
  const EOS = new Set(fmt.eos.map(idOf));
  const END = idOf(fmt.end);
  // Qwen3, Qwen3.5 and LFM3 can reason in a <think> block before answering. Off by default: the
  // template's non-thinking form is an empty block, which the models follow straight to the answer.
  const hasThink = fmt.think != null;
  const THINK = hasThink ? idOf(fmt.think[0]) : null, THINK_END = hasThink ? idOf(fmt.think[1]) : null;
  const family = fmt.family;
  const AFTER = fmt.after ? enc(fmt.after) : [];
  // The prompt for one user turn, and the tokens that close an assistant turn ending in `last`. Exposed
  // so bench/check_ref.mjs can check them against the native reference's token stream.
  const turnIds = (user, first) => enc((first ? fmt.start : '') + fmt.user(user, first) + fmt.open);
  const closeIds = last => [last, ...(EOS.has(last) ? [] : [END]), ...AFTER];

  // KV trimming re-rotates retained keys, so it needs every attention layer's RoPE frequencies.
  const headDim = kvNames.length ? shapes[kvNames[0]][3] : 0;
  const kvLayers = kvNames.filter(nm => nm.endsWith('.key')).map(nm => +nm.match(/\.(\d+)\./)[1]);
  // Not every hybrid is unsliceable, and the distinction is the state's shape. An unbounded accumulator
  // (Qwen3.5's past_recurrent, [1, 16, 128, 128] -- Gated DeltaNet) folds every token it has seen into a
  // fixed matrix with no sequence axis: there is no middle to drop, and trimming only the attention
  // layers would leave the two halves of the model disagreeing about what the context is. A short
  // convolution state (LFM3's past_conv, [1, 6, 2048] for conv_L_cache 7) is the opposite: six recent
  // activations, position-agnostic, and every token it covers survives any sane trim. So refuse only for
  // an accumulator, and let a conv-only hybrid be judged on its RoPE like any other model -- LFM3 is
  // still refused, but for the reason that is actually true of it (partial rotary).
  const accumulates = recurrentNames.some(nm => !nm.startsWith('past_conv.'));
  const rope = accumulates ? { reason: 'its recurrent state summarises the whole context and cannot be sliced' }
    : ropeTables(cfg, Math.max(numLayers, ...kvLayers.map(i => i + 1)), headDim, ropeTheta);
  const trimBlocked = rope.reason ?? null;
  if (trimBlocked && autoTrim) {
    console.warn(`autoTrim is not available for this model (${trimBlocked}); the context ends at maxContext.`);
    autoTrim = false;
  }

  // pos and cacheLen are kept in step, and a trim resets both: position_ids MUST stay dense in
  // [0, cacheLen + n). That is not a design preference, it is the only scheme the graph permits. The
  // rotary table is Sliced to exactly past_len + seq_len rows before position_ids indexes it, so there
  // is zero headroom -- feeding an absolute position after a trim is an out-of-bounds Gather and ORT
  // throws ("indices element out of data bounds"). A StreamingLLM-style gapped numbering (sinks at
  // 0..3, window at 100..223) is out for the same reason. Renumbering is therefore forced, and trimKV
  // below re-rotates the retained keys to match. attention_mask is sized to the cache as it now is.
  let past, pos, cacheLen;
  const initial = nm => new ort.Tensor(typeOf(nm), new (arrayFor(typeOf(nm)))(shapes[nm].reduce((a, b) => a * b, 1)), shapes[nm]);
  const reset = () => { if (past) Object.values(past).forEach(t => t.location === 'gpu-buffer' && t.dispose()); past = {}; pos = 0; cacheLen = 0;
    for (const nm of stateNames) past[nm] = initial(nm); };   // empty KV, zeroed recurrent state
  reset();
  async function step(ids, pick = argmax) {
    const n = ids.length, tot = pos + n;
    if (cacheLen + n > maxContext) {
      throw new Error(`KV cache ${cacheLen + n} exceeds maxContext ${maxContext} ` +
        `(${Math.round((cacheLen + n) * kvPerToken / 2 ** 20)} MB). ` +
        (trimBlocked ? 'Call reset() to start over, or raise maxContext.'
                     : 'Call trimKV() to drop older context, reset() to start over, or raise maxContext.'));
    }
    // The rotary Gather is unforgiving, so make a violated invariant say so here rather than surface
    // as a first-layer out-of-bounds error thirty-six layers away from the cause.
    if (pos !== cacheLen) {
      throw new Error(`position base ${pos} has drifted from cache length ${cacheLen}; ` +
        'position_ids must stay dense in [0, cacheLen + n).');
    }
    const feed = {
      input_ids: new ort.Tensor('int64', BigInt64Array.from(ids.map(BigInt)), [1, n]),
      attention_mask: new ort.Tensor('int64', new BigInt64Array(cacheLen + n).fill(1n), [1, cacheLen + n]),
      ...past,
    };
    if (wantsPositionIds) {
      feed.position_ids = new ort.Tensor(
        'int64', BigInt64Array.from({ length: n }, (_, i) => BigInt(pos + i)), [1, n]);
    }
    if (wantsLogitsToKeep) feed.num_logits_to_keep = new ort.Tensor('int64', BigInt64Array.of(1n), []);
    const out = await sess.run(feed);
    // The last row is the next-token distribution, however many rows the model returned.
    const rows = out.logits.dims[1], V = out.logits.dims[2];
    const lg = out.logits.data.subarray((rows - 1) * V, rows * V);
    const best = pick(lg);
    const top = keepLogits ? Array.from(lg) : null;  // copy only when diffing against a reference
    out.logits.dispose?.();
    for (const t of Object.values(past)) if (t.location === 'gpu-buffer') t.dispose();   // free old cache on GPU
    past = {}; for (const nm of stateNames) past[nm] = out[presentName(nm)];
    pos = tot; cacheLen += n;
    if (autoTrim && cacheLen >= trimAt) await trimKV();
    return { next: best, logits: top };
  }

  /**
   * Drop the middle of the KV cache, keeping `sink` entries from the front and `recent` from the back.
   *
   * Keeping a few tokens from the very start matters more than their content suggests: transformers park
   * a large share of attention on the first few positions regardless of meaning (the "attention sink"
   * behaviour StreamingLLM describes), and discarding them destabilises the distribution far more than
   * dropping an equivalent slice from the middle. Here the front of the conversation is also the system
   * prompt, so the sink carries useful context too.
   *
   * The subtle part is position. This export bakes RoPE into K *before* the cache, and it slices the
   * rotary cos/sin table to the current sequence length -- so position_ids must stay below cacheLen + n,
   * and simply continuing to count absolute positions after a trim fails outright with
   * "indices element out of data bounds" from the rotary Gather. Positions therefore have to be
   * renumbered contiguously, which leaves the surviving keys carrying the phase of where they used to be.
   *
   * So the retained window is re-rotated. RoPE here is the split-half convention: for head dim d, element
   * i pairs with i + d/2 and is rotated by theta_i * position, with theta_i from ropeTables (per layer:
   * Gemma 3 uses a different base for its sliding and global layers, Llama 3.x rescales the low
   * frequencies). Moving a key from position p to p' is a plane rotation of that pair by
   * theta_i * (p' - p). Every entry in the window shifts by the same amount, so the angle is constant per
   * layer and the cosines are computed once. Values are not rotated -- RoPE applies to K only. The sink
   * entries keep positions 0..sink-1 and need no rotation at all. bench/kv_trim.mjs checks the result
   * against a fresh prefill at layer 0, whose keys depend only on token and position.
   *
   * Returns the number of entries dropped. Refused in two cases, for different reasons: a model carrying
   * an unbounded recurrent state (Qwen3.5's past_recurrent), where there is nothing to cut because the
   * state has no sequence axis, and a RoPE variant ropeTables does not reproduce exactly (YaRN, partial
   * rotary), where the rotation would be wrong and a wrong rotation does not fail -- it quietly scrambles
   * every retained key. The second is a limit of this implementation rather than of the method.
   */
  async function trimKV({ sink = sinkTokens, recent = recentTokens } = {}) {
    if (trimBlocked) throw new Error(`trimKV is not available for this model: ${trimBlocked}. Call reset() instead.`);
    if (cacheLen <= sink + recent) return 0;
    if (dtype !== 'float32') {
      throw new Error(`trimKV supports float32 KV only (this session uses ${dtype}); ` +
        're-rotation would need float16 conversion.');
    }
    const keepFrom = cacheLen - recent;      // first retained index of the tail
    const newLen = sink + recent;
    const delta = sink - keepFrom;           // every retained tail entry moves by this much (negative)

    // Rotation for the shift, per layer and pair index. cos is even and sin odd, so one table serves both
    // halves. Head dim follows the model: 64 for Llama 3.2 1B, 128 for Qwen, 256 for Gemma 3.
    const HD = headDim;
    const half = HD / 2;
    const rot = rope.inv.map(inv => {
      const cosD = new Float64Array(half), sinD = new Float64Array(half);
      for (let i = 0; i < half; i++) { cosD[i] = Math.cos(inv[i] * delta); sinD[i] = Math.sin(inv[i] * delta); }
      return { cosD, sinD };
    });

    const next = {};
    for (const name of kvNames) {
      {
        const kind = name.endsWith('.key') ? 'key' : 'value';
        const { cosD, sinD } = rot[+name.match(/\.(\d+)\./)[1]];
        const t = past[name];
        // A gpu-buffer tensor must come back to the CPU to be sliced; getData(true) releases the GPU copy.
        const data = t.location === 'gpu-buffer' ? await t.getData(true) : t.data;
        const heads = t.dims[1];
        const out = new data.constructor(heads * newLen * HD);
        for (let h = 0; h < heads; h++) {
          const src = h * cacheLen * HD;
          const dst = h * newLen * HD;
          out.set(data.subarray(src, src + sink * HD), dst);
          out.set(data.subarray(src + keepFrom * HD, src + cacheLen * HD), dst + sink * HD);

          if (kind === 'key') {
            for (let p = 0; p < recent; p++) {
              const base = dst + (sink + p) * HD;
              for (let j = 0; j < half; j++) {
                const a = out[base + j], b = out[base + j + half];
                out[base + j] = a * cosD[j] - b * sinD[j];
                out[base + j + half] = b * cosD[j] + a * sinD[j];
              }
            }
          }
        }
        next[name] = new ort.Tensor(t.type, out, [1, heads, newLen, HD]);
      }
    }
    for (const t of Object.values(past)) if (t.location === 'gpu-buffer') t.dispose();
    past = next;
    const dropped = cacheLen - newLen;
    cacheLen = newLen;
    pos = newLen;             // positions are renumbered, so the counter follows the cache
    return dropped;
  }

  // `opts.sampling` overrides the engine's setting for one call; reference checks pass nothing and get
  // whatever the engine was created with (greedy by default).
  async function generate(ids, maxNew, onTok, opts = {}) {
    const picker = makePicker(opts.sampling ?? sampling), pick = lg => picker.pick(lg);
    const out = []; const t0 = performance.now(); let r = await step(ids, pick), firstLogits = r.logits; const t = performance.now();
    let truncated = false;
    for (let i = 0; i < maxNew; i++) {
      out.push(r.next); picker.note(r.next); onTok?.(r.next);
      if (EOS.has(r.next) || i === maxNew - 1) break;
      // Stop at the context ceiling rather than throw mid-reply. Keep room for the turn close (the last
      // token, the end-of-turn token and any text after it) unless the cache trims itself.
      if (!autoTrim && cacheLen + 1 + (opts.reserve ?? 0) > maxContext) { truncated = true; break; }
      r = await step([r.next], pick);
    }
    return { tokens: out, firstLogits, truncated, prefillMs: t - t0, decodeMs: performance.now() - t };
  }

  // Split generated ids into the reasoning and the answer. With thinking on, the prompt already opened
  // the <think> block, so everything up to </think> is reasoning (and all of it, if the turn was cut off
  // before the block closed). With thinking off the block is already closed, but a model can still emit a
  // stray </think> (LFM3 does, after a draft answer); what comes before it is treated as reasoning too, so
  // the tag never reaches the reply. End-of-turn tokens are dropped. Safe to call on a partial turn while
  // streaming. The tokenizer throws on an empty id list, which a reply still inside its <think> block has.
  const decodeIds = ids => (ids.length ? tok.decode(ids) : '');
  function splitReply(ids) {
    const body = ids.filter(t => !EOS.has(t));
    if (!hasThink) return { text: decodeIds(body), thinking: '' };
    const end = body.indexOf(THINK_END);
    if (!thinking && end < 0) return { text: decodeIds(body), thinking: '' };
    const reasoning = end < 0 ? body : body.slice(0, end);
    const answer = end < 0 ? [] : body.slice(end + 1);
    return { text: decodeIds(answer).replace(/^\s+/, ''), thinking: decodeIds(reasoning.filter(t => t !== THINK)).trim() };
  }
  let started = false;
  const resetChat = () => { reset(); started = false; };
  async function chatTurn(user, maxNew, onTok, opts = {}) {
    const ids = turnIds(user, !started);
    // Refuse a turn whose prompt cannot fit (with room for a reply and the turn close), rather than fail
    // inside it. A reply that reaches the ceiling ends early with truncated: true. A model that cannot be
    // trimmed needs the caller to reset; the others can trimKV() first.
    const CLOSE = 2 + AFTER.length, MIN_REPLY = 16;
    if (!autoTrim && pos + ids.length + MIN_REPLY + CLOSE > maxContext) {
      const e = new Error(`the conversation is ${pos} tokens and this message ${ids.length}; maxContext is ${maxContext}`);
      e.code = 'CONTEXT_FULL'; throw e;
    }
    started = true;
    const tP = performance.now(); const g = await generate(ids, maxNew, onTok, { ...opts, reserve: CLOSE }); const ms = performance.now() - tP;
    // close the assistant turn in the KV cache (if we stopped on EOS it is already there)
    const last = g.tokens[g.tokens.length - 1];
    await step(closeIds(last));   // last token + turn close, one call
    const reply = splitReply(g.tokens);
    // Why the turn ended: the model finished, the reply budget ran out, or the context did.
    const stopped = EOS.has(last) ? 'eos' : g.truncated ? 'context' : 'length';
    return { prefillMs: g.prefillMs, promptTokens: ids.length, genTokens: g.tokens.length, truncated: g.truncated, stopped, text: reply.text,
      thinking: reply.thinking, ms, ctx: pos, tokPerS: g.tokens.length / (g.decodeMs / 1000) };
  }
  // Releasing matters more here than usual: each session owns ~1.15 GB of weights inside a 4 GiB
  // address space, so two live sessions is tight and three reliably throws std::bad_alloc.
  const dispose = async () => {
    reset();
    await sess.release?.();
  };

  return { loadMs, step, generate, chatTurn, reset: resetChat, decode: decodeIds, splitReply, turnIds, closeIds,
    trimKV, dispose, maxContext, kvDtype: dtype, layers, hybrid, eos: [...EOS], kvBytesPerToken: kvPerToken,
    canTrim: !trimBlocked, trimBlocked, family, thinking: hasThink && thinking,
    // The model card's settings for this model and mode; applying them is the caller's choice.
    recommendedSampling: RECOMMENDED_SAMPLING[family][hasThink && thinking ? 'thinking' : 'instruct'],
    get sampling() { return sampling; }, set sampling(s) { sampling = s ?? GREEDY; },
    get ctx() { return pos; }, get cacheLen() { return cacheLen; },
    // One cache tensor by input name (e.g. past_key_values.0.key), for tests that inspect the cache.
    cacheTensor: nm => past[nm],
    // KV grows with context; a hybrid model's recurrent state is a fixed cost on top (~19 MB for Qwen3.5
    // 0.8B) that is there from the first token.
    get kvMB() { return Math.round((cacheLen * kvPerToken + stateBytes) / 2 ** 20); } };
}
