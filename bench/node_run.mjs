// WASM CPU run in Node: same engine and same .wasm the browser loads, no page.
// Usage: node --expose-gc bench/node_run.mjs <modelDir> exact|chat [turns] [maxNew]
import fs from 'fs';
import { hookWasmMemory, heapMB, createEngine } from '../src/engine.mjs';
hookWasmMemory();
const ort = await import('onnxruntime-web');
const { Tokenizer } = await import('@huggingface/tokenizers');
// THREADS=n to exercise the kernel's column-split across ORT's thread pool; 1 keeps the
// apples-to-apples comparison with the stock 0.20 tok/s baseline.
ort.env.wasm.numThreads = Number(process.env.THREADS || 1);
ort.env.logLevel = 'warning';   // so the custom kernel's activation line is visible
const [dir = 'model', mode = 'exact', turns = '4', maxNew = '48'] = process.argv.slice(2);
const tok = new Tokenizer(JSON.parse(fs.readFileSync(`${dir}/tokenizer.json`)), JSON.parse(fs.readFileSync(`${dir}/tokenizer_config.json`)));
const rss = () => Math.round(process.memoryUsage().rss / 2 ** 20);
let model = new Uint8Array(fs.readFileSync(`${dir}/model.onnx`)), data = new Uint8Array(fs.readFileSync(`${dir}/model.onnx_data`));
// config.json tells the engine the layer count and, for Qwen3.5, which layers are linear attention.
const config = fs.existsSync(`${dir}/config.json`) ? JSON.parse(fs.readFileSync(`${dir}/config.json`)) : null;
const eng = await createEngine(ort, tok, { model, data, ep: 'wasm', config, thinking: process.env.THINKING === '1' });
model = data = null; globalThis.gc?.();
console.log(`loaded in ${(eng.loadMs / 1000).toFixed(1)}s, wasm heap ${heapMB()} MB, rss ${rss()} MB, ` +
  `${eng.layers} layers${eng.hybrid ? ' (hybrid)' : ''}, ${(eng.kvBytesPerToken / 1024).toFixed(0)} KB KV/token`);
if (mode === 'exact') {
  const ref = JSON.parse(fs.readFileSync('refs/reference.json'));
  const n = Number(process.env.N || 8), g = await eng.generate(ref.prompt_ids, n);
  // refs/reference.json holds 32 tokens. Generating more than that is fine (it shows EOS behaviour and
  // long-run stability), but only the first 32 can be *compared* -- scoring past the end of the reference
  // would count "no reference available" as a mismatch and understate agreement.
  const cmpLen = Math.min(g.tokens.length, ref.tokens.length);
  const m = g.tokens.slice(0, cmpLen).findIndex((t, i) => t !== ref.tokens[i]);
  const matched = m === -1 ? cmpLen : m;
  const extra = g.tokens.length > cmpLen ? `, ${g.tokens.length - cmpLen} further tokens generated (beyond the reference)` : '';
  console.log(`exact: ${matched}/${cmpLen} tokens match${extra}, ${(g.tokens.length / (g.decodeMs / 1000)).toFixed(2)} tok/s, heap ${heapMB()} MB`);
  console.log('text:', tok.decode(g.tokens));
} else {
  const Q = ['Explain in two sentences why the sky is blue.', 'Now explain it to a five year old.', 'What color is the sky on Mars, and why?', 'What was my very first question?'];
  for (let i = 0; i < +turns; i++) {
    const r = await eng.chatTurn(Q[i % Q.length], +maxNew);
    console.log(`turn ${i + 1}: ctx ${r.ctx}, +${r.genTokens} at ${r.tokPerS.toFixed(2)} tok/s, heap ${heapMB()} MB, rss ${rss()} MB\n  > ${r.text.replace(/\n/g, ' ')}`);
  }
}
