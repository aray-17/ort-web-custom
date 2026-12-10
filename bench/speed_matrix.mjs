// Prefill and decode rates for one model on one runtime, so the custom kernel can be compared against
// stock onnxruntime-web across every architecture this runtime carries -- not just the one it began on.
//
// Usage: THREADS=1 WASM_DIR=vendor/ort-custom node bench/speed_matrix.mjs <modelDir> [promptTokens] [maxNew]
//        prints one JSON object
//
// THREADS=1 by default, matching FINDINGS section 5: the stock 0.20 tok/s baseline and the custom 5.39
// tok/s beside it were both single-threaded, which is the only apples-to-apples comparison of the kernel
// itself. Threading is a separate, additive win and is measured elsewhere.
//
// The prompt is plain text encoded by each model's own tokenizer, not a chat-formatted turn: rates are
// per token, and this keeps one family's chat template out of another family's measurement.
import fs from 'fs';
import { hookWasmMemory, heapMB, createEngine, GREEDY } from '../src/engine.mjs';
hookWasmMemory();
const ort = await import('onnxruntime-web');
const { Tokenizer } = await import('@huggingface/tokenizers');
ort.env.wasm.numThreads = Number(process.env.THREADS || 1);
if (process.env.WASM_DIR) {
  const at = f => new URL(`${process.env.WASM_DIR.replace(/\/$/, '')}/${f}`, `file://${process.cwd()}/`).href;
  ort.env.wasm.wasmPaths = { mjs: at('ort-wasm-simd-threaded.mjs'), wasm: at('ort-wasm-simd-threaded.wasm') };
}
// ORT's WASM module writes its log straight to the process file descriptors, bypassing Node's console
// (see bench/kernel_active.mjs), so this process cannot observe its own kernel line by hooking console.
// bench/speed_matrix_all.sh captures stdout and stderr and records whether the mark appeared.
ort.env.logLevel = 'warning';   // so 'ort-web-custom: WASM SIMD MatMulNBits kernel active' is emitted

const [dir, promptTokens = '192', maxNew = '8'] = process.argv.slice(2);
if (!dir) { console.error('usage: node bench/speed_matrix.mjs <modelDir> [promptTokens] [maxNew]'); process.exit(2); }

const PASSAGE = 'A WebAssembly module addresses memory through a 32-bit index space, so a single instance ' +
  'can address at most four gigabytes. Weights held in the heap compete directly with activations and the ' +
  'key-value cache. The sky appears blue because molecules in the air scatter short-wavelength light more ' +
  'strongly than long-wavelength light, which is Rayleigh scattering. ';

const tok = new Tokenizer(JSON.parse(fs.readFileSync(`${dir}/tokenizer.json`)),
                          JSON.parse(fs.readFileSync(`${dir}/tokenizer_config.json`)));
const config = JSON.parse(fs.readFileSync(`${dir}/config.json`));
let data;
if (fs.existsSync(`${dir}/model.json`)) {
  data = JSON.parse(fs.readFileSync(`${dir}/model.json`)).externalData
    .map(path => ({ path, data: new Uint8Array(fs.readFileSync(`${dir}/${path}`)) }));
} else {
  data = [{ path: 'model.onnx_data', data: new Uint8Array(fs.readFileSync(`${dir}/model.onnx_data`)) }];
}
const eng = await createEngine(ort, tok, { model: new Uint8Array(fs.readFileSync(`${dir}/model.onnx`)), data,
  ep: 'wasm', config, maxContext: 4096 });

// Encode the passage repeatedly until it reaches the target length, then trim: each tokenizer splits the
// same text differently, so matching token counts matters more than matching characters.
const want = Number(promptTokens);
let ids = [];
while (ids.length < want) ids = ids.concat(Array.from(tok.encode(PASSAGE).ids ?? tok.encode(PASSAGE)));
ids = ids.slice(0, want);

eng.reset();
const g = await eng.generate(ids, Number(maxNew), null, { sampling: GREEDY });
const out = {
  model: dir, runtime: process.env.WASM_DIR ?? 'installed',
  threads: ort.env.wasm.numThreads, loadMs: Math.round(eng.loadMs),
  promptTokens: ids.length, prefillMs: Math.round(g.prefillMs),
  prefillTokPerS: +(ids.length / (g.prefillMs / 1000)).toFixed(2),
  genTokens: g.tokens.length, decodeMs: Math.round(g.decodeMs),
  decodeTokPerS: +((g.tokens.length - 1) / (g.decodeMs / 1000)).toFixed(3),
  heap: heapMB(),
};
console.log('RESULT ' + JSON.stringify(out));
