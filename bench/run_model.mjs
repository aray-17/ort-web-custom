import fs from 'fs';
import { hookWasmMemory, heapMB, createEngine } from '../src/engine.mjs';
hookWasmMemory();
const ort = await import('onnxruntime-web');
ort.env.wasm.numThreads = Number(process.env.THREADS || 1);
ort.env.logLevel = 'warning';
const dir = process.argv[2] || 'model';
const { Tokenizer } = await import('@huggingface/tokenizers');
const tok = new Tokenizer(JSON.parse(fs.readFileSync(`${dir}/tokenizer.json`)), JSON.parse(fs.readFileSync(`${dir}/tokenizer_config.json`)));
const rss = () => Math.round(process.memoryUsage().rss / 2 ** 20);
let model = new Uint8Array(fs.readFileSync(`${dir}/model.onnx`));
// Node's readFileSync caps at 2 GiB, and the 3B weights are 2.3 GB. onnxruntime-web accepts a path for
// external data and streams it in that case, so hand it the path rather than the bytes.
const dataPath = `${dir}/model.onnx_data`;
const dataBytes = fs.statSync(dataPath).size;
let data = dataBytes < 2 ** 31 ? new Uint8Array(fs.readFileSync(dataPath)) : dataPath;
console.log(`model.onnx ${(model.byteLength/2**20).toFixed(0)} MB, data ${(dataBytes/2**20).toFixed(0)} MB` +
  (typeof data === 'string' ? ' (streamed by path: over Node\'s 2 GiB readFileSync cap)' : ''));
const t0 = Date.now();
const eng = await createEngine(ort, tok, { model, data, ep: 'wasm', numLayers: Number(process.env.LAYERS || 28), maxContext: 2048 });
model = data = null; globalThis.gc?.();
console.log(`loaded in ${((Date.now()-t0)/1000).toFixed(1)}s, wasm heap ${heapMB()} MB, rss ${rss()} MB, layers ok, posIds=${eng.kvDtype}`);
const r = await eng.chatTurn('Write a Python function that reverses a string.', 64);
console.log(`gen: ${r.genTokens} tok @ ${r.tokPerS.toFixed(2)} tok/s, ctx ${r.ctx}, heap ${heapMB()} MB`);
console.log('---\n' + r.text.slice(0, 400));
