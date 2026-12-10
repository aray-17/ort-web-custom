// Runs ORT-web (WASM + WebGPU EP) inside a module Worker so the UI thread never blocks.
import { hookWasmMemory, heapMB, createEngine, GREEDY } from '../src/engine.mjs';
import { scoreReference } from '../bench/refcheck.mjs';
hookWasmMemory();

const post = (type, body = {}) => postMessage({ type, ...body });
let ort, tok, eng, verifyRef = null, busy = false;
// Engines kept resident by load({ keep: true }): bench/check_ref_browser.py --ballast uses one, so the
// model under test is loaded into an already-occupied heap.
const kept = [];
let runtimeKey = null;   // which bundle + .wasm this worker initialised; it cannot change afterwards

// Only these bundles request the un-suffixed dist/ort-wasm-simd-threaded.{mjs,wasm}, which is the pair
// custom/install.sh replaces. Every other bundle loads a *.jspi.* / *.asyncify.* / *.jsep.* artifact, so
// running the WASM EP under one of those would quietly execute stock MatMulNBits and look like success.
const CPU_ARTIFACT_BUNDLES = new Set(['ort.wasm.min.mjs', 'ort.wasm.mjs', 'ort.wasm.bundle.min.mjs']);

// The patched kernel announces itself once via LOGS_DEFAULT(WARNING). Forward that to the UI and to
// headless drivers, so "the custom artifact is loaded" is observed rather than assumed.
const KERNEL_MARK = 'ort-web-custom: WASM SIMD MatMulNBits kernel active';
let kernelActive = false;
for (const level of ['warn', 'error', 'log']) {
  const orig = console[level].bind(console);
  console[level] = (...args) => {
    if (!kernelActive && args.some(x => typeof x === 'string' && x.includes(KERNEL_MARK))) {
      kernelActive = true;
      post('kernel', { active: true });
    }
    orig(...args);
  };
}

async function load({ ep = 'webgpu', bundle = 'ort.jspi.min.mjs', modelBase = '../model', threads = 0,
                      wasmPaths = null, numLayers, maxContext = 4096, autoTrim = false, thinking = false,
                      refUrl = null, keep = false, keepLogits = false,
                      runtime = 'ort-custom', kvDtype = 'auto' }) {
  // 'wasm' is the CPU EP on a prebuilt runtime under vendor/. Point ORT there directly, so the workbench
  // runs the custom kernel from a clean clone without custom/install.sh rewriting node_modules.
  //
  // `runtime` names the directory, so the address model is a caller's choice rather than this file's:
  // 'ort-custom' is the wasm32 build shipped here, and any other vendored build -- a 64-bit one, a
  // differently tuned one -- is selected by name without forking this worker. wasmPaths: 'installed'
  // uses node_modules, and an explicit {mjs, wasm} pair overrides all of it.
  if (ep === 'wasm' && !runtime) throw new Error('the WASM CPU EP needs a runtime directory under vendor/');
  const rt = ep === 'wasm' ? runtime : null;
  if (rt) {
    ep = 'wasm';
    if (wasmPaths === null) {
      const at = f => new URL(`../vendor/${rt}/${f}`, import.meta.url).href;
      wasmPaths = { mjs: at('ort-wasm-simd-threaded.mjs'), wasm: at('ort-wasm-simd-threaded.wasm') };
    }
  }
  if (wasmPaths === 'installed') wasmPaths = null;
  if (ep === 'wasm' && !CPU_ARTIFACT_BUNDLES.has(bundle)) {
    throw new Error(`The WASM CPU EP must run under a wasm bundle (${[...CPU_ARTIFACT_BUNDLES].join(', ')}). ` +
      `"${bundle}" loads a different .wasm artifact, so custom/install.sh would have no effect and you ` +
      `would be measuring the stock kernel.`);
  }
  // Release the previous model before fetching the next one: each session owns its weights inside the
  // heap, and the incoming weights sit in JS memory alongside it until the session is created.
  if (keep && eng) kept.push(eng); else await eng?.dispose?.();
  eng = null;
  post('status', { msg: `Loading runtime (${bundle})` });
  // One runtime per worker: a second import would be a second WASM instance, and settings such as
  // wasmPaths only take effect before the first session.
  const key = `${bundle} ${JSON.stringify(wasmPaths)}`;
  if (runtimeKey && runtimeKey !== key) {
    throw new Error('This page already initialised a different runtime, and a WASM runtime cannot be swapped once ' +
      'loaded. Reload the page to switch between the WASM and WebGPU runtimes.');
  }
  runtimeKey = key;
  ort ??= await import(`../node_modules/onnxruntime-web/dist/${bundle}`);
  ort.env.logLevel = 'warning';   // so the kernel's activation line is emitted
  // On WebGPU the weights live on the device, so one thread is right. On the CPU EP the MatMulNBits
  // kernel splits columns across ORT's thread pool. Leaving two cores out beats using every core:
  // measured on an M1 Pro (6 performance + 2 efficiency), 6 threads gave 20.8 tok/s and 8 gave 19.1,
  // because work handed to an efficiency core holds up the whole column split.
  ort.env.wasm.numThreads = threads > 0 ? threads
    : ep === 'wasm' ? Math.max(1, Math.min((navigator.hardwareConcurrency || 4) - 2, 8))
    : 1;
  ort.env.wasm.proxy = false;
  // Point at a locally built artifact (custom/build_ort_wasm.sh output) without touching node_modules.
  if (wasmPaths) ort.env.wasm.wasmPaths = wasmPaths;
  const { Tokenizer } = await import('../node_modules/@huggingface/tokenizers/dist/tokenizers.mjs');
  const [tj, tc] = await Promise.all([fetch(`${modelBase}/tokenizer.json`), fetch(`${modelBase}/tokenizer_config.json`)]);
  if (!tj.ok) throw new Error(`Model files not found at ${modelBase}. Run tools/convert.py first.`);
  tok = new Tokenizer(await tj.json(), await tc.json());
  // config.json gives the engine the layer count and, for Qwen3.5, which layers are linear attention --
  // it needs both before the session exists to pin the right cache outputs to the GPU.
  let config = null;
  try { const r = await fetch(`${modelBase}/config.json`); if (r.ok) config = await r.json(); } catch { /* numLayers fallback */ }
  verifyRef = refUrl;

  let adapter = null;
  if (ep === 'webgpu') {
    if (!self.navigator.gpu) throw new Error('WebGPU is not available in this worker. Use Chrome or Edge 121+.');
    const a = await navigator.gpu.requestAdapter();
    if (!a) throw new Error('No WebGPU adapter found.');
    adapter = { vendor: a.info?.vendor, arch: a.info?.architecture, f16: a.features.has('shader-f16'), maxBufferMB: Math.round(a.limits.maxBufferSize / 2 ** 20) };
  }
  post('status', { msg: 'Fetching model graph and weights' });
  const model = new Uint8Array(await (await fetch(`${modelBase}/model.onnx`)).arrayBuffer());
  // Which weight files to fetch. model.json lists them when the external data has been sharded by
  // tools/shard_external.py; without it there is a single model.onnx_data. Sharding is not cosmetic:
  // Chromium fails a single fetch of a ~2.3 GB file outright, so a one-file 3B never loads in a browser.
  let files = ['model.onnx_data'];
  try {
    const manifest = await fetch(`${modelBase}/model.json`);
    if (manifest.ok) files = (await manifest.json()).externalData ?? files;
  } catch { /* no manifest: single-file layout */ }

  // Always take the bytes, never a Blob. The JSPI build accepts a Blob, but it buys nothing measurable
  // (FINDINGS.md section 5a: asyncify handed a Uint8Array also sits at a 23 MB heap, because the WebGPU
  // EP uploads to the device and frees the staging either way) and it actively breaks large models:
  // Blobs accumulate against a browser storage quota, so fetching 2.14 GB of weights as Blobs fails on
  // the *third and smallest* shard, after ~1.86 GB has already succeeded.
  const streamed = false;
  const parts = [];
  for (let i = 0; i < files.length; i++) {
    post('status', { msg: `Fetching weights (${i + 1} of ${files.length})` });
    const res = await fetch(`${modelBase}/${files[i]}`);
    if (!res.ok) throw new Error(`${files[i]}: HTTP ${res.status}`);
    parts.push(new Uint8Array(await res.arrayBuffer()));
  }
  const data = files.map((path, i) => ({ path, data: parts[i] }));
  const dataMB = Math.round(parts.reduce((n, p) => n + (p.size ?? p.byteLength), 0) / 2 ** 20);
  post('status', { msg: `Creating session on ${ep}` });
  eng = await createEngine(ort, tok, { model, data, ep, kvOnGpu: ep === 'webgpu', numLayers, config, maxContext,
                                       autoTrim, thinking, keepLogits, kvDtype });
  // Non-streamed loads hold the weights twice for the duration of session creation (once in this JS
  // Uint8Array, once inside the WASM heap). Drop our reference immediately so the JS copy can be collected;
  // heapMB() only sees WebAssembly.Memory, so jsHeapMB is reported alongside it to keep that cost visible.
  const jsHeapMB = () => (performance.memory ? Math.round(performance.memory.usedJSHeapSize / 2 ** 20) : null);
  post('loaded', {
    ep, bundle, adapter, modelBase, runtime: runtime ?? null, numLayers: eng.layers, hybrid: eng.hybrid, kvBytesPerToken: eng.kvBytesPerToken,
    canTrim: eng.canTrim, trimBlocked: eng.trimBlocked, thinking: eng.thinking, family: eng.family,
    threads: ort.env.wasm.numThreads, streamed, kernelActive,
    loadMs: eng.loadMs, heap: heapMB(), jsHeap: jsHeapMB(), dataMB,
  });
}

async function chat({ text, maxNew = 512, decoding = 'recommended' }) {
  const toks = []; let shown = '', shownThinking = ''; let tLast = performance.now();
  const sampling = decoding === 'greedy' ? GREEDY : eng.recommendedSampling;
  let r;
  try {
    r = await eng.chatTurn(text, maxNew, id => {
      toks.push(id);
      // splitReply drops end-of-turn tokens by id and separates a <think> block from the answer; filtering
      // by a fixed id threshold would eat real text in Qwen3.5's 248k vocabulary. Send deltas, not the
      // whole text, so a 2,000-token reasoning block does not cost O(n^2) in messages.
      const { text: full, thinking } = eng.splitReply(toks);
      const now = performance.now();
      post('token', { delta: full.slice(shown.length), thinkingDelta: thinking.slice(shownThinking.length),
                      heap: heapMB(), ctx: eng.ctx, ms: now - tLast });
      shown = full; shownThinking = thinking; tLast = now;
    }, { sampling });
  } catch (e) {
    if (e.code !== 'CONTEXT_FULL') throw e;
    return post('context-full', { msg: `The conversation is full (${eng.ctx} of ${eng.maxContext} tokens). ` +
      (eng.canTrim ? 'Clear it, or load with autoTrim to drop older turns.' : `This model's context cannot be trimmed (${eng.trimBlocked}): clear the conversation to continue.`) });
  }
  post('turn', { ...r, heap: heapMB(), kernelActive, decoding });
}

async function verify({ refUrl, n = 8 }) {
  refUrl ??= verifyRef ?? '../refs/reference.json';
  const ref = await (await fetch(refUrl)).json();
  // Two reference formats: the original single prompt (refs/reference.json, Qwen2.5 1.5B), and the
  // multi-turn conversations bench/native_ref.py writes, whose first chunk is the turn-1 prompt.
  const promptIds = ref.prompt_ids ?? ref.tokens.slice(0, ref.chunks[0]);
  const expected = ref.prompt_ids ? ref.tokens : ref.turns[0].generated;
  n = Math.min(n, expected.length);
  eng.reset();
  const g = await eng.generate(promptIds, n, null, { sampling: GREEDY });   // references are greedy
  const m = g.tokens.findIndex((t, i) => t !== expected[i]);
  eng.reset();
  post('verify', { kernelActive, match: m === -1 ? g.tokens.length : m, of: g.tokens.length, text: eng.decode(g.tokens), tokPerS: g.tokens.length / (g.decodeMs / 1000), heap: heapMB() });
}

// Teacher-forced agreement with a native reference, in the browser (see bench/refcheck.mjs).
async function refcheck({ refUrl }) {
  const ref = await (await fetch(refUrl ?? verifyRef)).json();
  const r = await scoreReference(eng, ref, ids => eng.decode(ids));
  post('refcheck', { ...r, heap: heapMB(), kernelActive, layers: eng.layers, hybrid: eng.hybrid, ort: ref.ort });
}

// Throughput on a fixed prompt: prefill tokens/s over a ~300-token prompt, then greedy decode tokens/s.
// Greedy so every runtime decodes the same tokens; best of `runs` to keep a stray GC pause out of it.
const SPEED_PROMPT = 'Summarise the following in three sentences.\n\n' + Array.from({ length: 12 }, (_, i) =>
  `Paragraph ${i + 1}: browsers can now run language models locally, using WebAssembly for the CPU and ` +
  'WebGPU for the graphics card, which keeps the conversation on the device.').join('\n');
async function speed({ maxNew = 128, runs = 2 }) {
  let best = null;
  for (let i = 0; i < runs; i++) {
    eng.reset();
    // Qwen keeps the bare ChatML prompt its published figures were measured with; every other family
    // gets its own chat format, opening turn included (BOS, system header).
    const ids = eng.family.startsWith('qwen')
      ? Array.from(tok.encode(`<|im_start|>user\n${SPEED_PROMPT}<|im_end|>\n<|im_start|>assistant\n`).ids)
      : eng.turnIds(SPEED_PROMPT, true);
    const g = await eng.generate(ids, maxNew, null, { sampling: GREEDY });
    const r = { promptTokens: ids.length, prefillTokPerS: ids.length / (g.prefillMs / 1000),
                genTokens: g.tokens.length, decodeTokPerS: (g.tokens.length - 1) / (g.decodeMs / 1000) };
    if (!best || r.decodeTokPerS > best.decodeTokPerS) best = r;
  }
  eng.reset();
  post('speed', { ...best, heap: heapMB(), threads: ort.env.wasm.numThreads, kernelActive });
}

onmessage = async ({ data: msg }) => {
  if (busy) return post('error', { msg: 'Still working on the previous request.' });
  busy = true;
  try {
    if (msg.type === 'load') await load(msg);
    else if (msg.type === 'chat') await chat(msg);
    else if (msg.type === 'verify') await verify(msg);
    else if (msg.type === 'refcheck') await refcheck(msg);
    else if (msg.type === 'speed') await speed(msg);
    else if (msg.type === 'reset') { eng.reset(); post('status', { msg: 'Conversation cleared' }); }
  } catch (e) { post('error', { msg: e?.message || String(e) }); }
  busy = false;
  post('idle');
};
