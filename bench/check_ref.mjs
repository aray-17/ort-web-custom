// Teacher-force a converted model through a bench/native_ref.py conversation on the WASM CPU EP and score
// top-1 agreement at every position the native reference generated, turn by turn.
// Usage: [WASM_DIR=vendor/ort-custom] THREADS=6 node bench/check_ref.mjs <modelDir> <refs/x.json>
// Exits non-zero if the engine's chat format does not reproduce the reference's prompts, below MIN_AGREE
// (default 0.95) overall, or if any turn after the first falls below TURN_MIN (default 0.8) -- a broken cross-turn cache collapses a whole turn, it does not flip one token.
// Each miss prints the logit margin by which the reference's token lost: a converted model that requantizes
// the embedding/lm_head (Qwen2.5, Qwen3) is expected to flip near-ties, not tokens it was sure about.
import fs from 'fs';
import { hookWasmMemory, heapMB, createEngine } from '../src/engine.mjs';
import { scoreReference, checkPrompts } from './refcheck.mjs';
hookWasmMemory();
const ort = await import('onnxruntime-web');
const { Tokenizer } = await import('@huggingface/tokenizers');
ort.env.wasm.numThreads = Number(process.env.THREADS || 6);
// WASM_DIR=vendor/ort-custom runs a vendored runtime without installing it into node_modules.
if (process.env.WASM_DIR) {
  const at = f => new URL(`${process.env.WASM_DIR.replace(/\/$/, '')}/${f}`, `file://${process.cwd()}/`).href;
  ort.env.wasm.wasmPaths = { mjs: at('ort-wasm-simd-threaded.mjs'), wasm: at('ort-wasm-simd-threaded.wasm') };
}
ort.env.logLevel = 'error';
const [dir, refPath] = process.argv.slice(2);
if (!dir || !refPath) { console.error('usage: node bench/check_ref.mjs <modelDir> <refs/x.json>'); process.exit(2); }
const ref = JSON.parse(fs.readFileSync(refPath));
const tok = new Tokenizer(JSON.parse(fs.readFileSync(`${dir}/tokenizer.json`)), JSON.parse(fs.readFileSync(`${dir}/tokenizer_config.json`)));
const config = JSON.parse(fs.readFileSync(`${dir}/config.json`));
const man = JSON.parse(fs.readFileSync(`${dir}/model.json`));
const data = man.externalData.map(path => ({ path, data: new Uint8Array(fs.readFileSync(`${dir}/${path}`)) }));
const eng = await createEngine(ort, tok, { model: new Uint8Array(fs.readFileSync(`${dir}/model.onnx`)), data,
  ep: 'wasm', config, maxContext: 8192, keepLogits: true, date: ref.date });

// The engine's chat format must reproduce the reference's prompts, or the agreement below says nothing
// about what chatTurn feeds the model.
const promptDiffs = checkPrompts(eng, ref, ids => tok.decode(ids));
promptDiffs.forEach(d => console.log(`  prompt mismatch, ${d}`));
console.log(`chat format (${eng.family}): ${promptDiffs.length ? 'MISMATCH' : 'matches the reference prompts'}`);

const r = await scoreReference(eng, ref, ids => tok.decode(ids), {
  minAgree: Number(process.env.MIN_AGREE || 0.95), turnMin: Number(process.env.TURN_MIN || 0.8) });
r.lines.forEach(l => console.log(l));
r.misses.forEach(m => console.log(`  miss, ${m}`));
console.log(`overall top-1 agreement ${r.agreement.toFixed(4)} (${r.ok}/${r.n}) vs native ORT ${ref.ort}, ` +
  `${eng.layers} layers${eng.hybrid ? ' hybrid' : ''}, heap ${heapMB()} MB, ${(r.ms / 1000).toFixed(1)}s`);
if (!r.pass || promptDiffs.length) { console.log('FAIL: below MIN_AGREE overall, TURN_MIN in a later turn, or a chat-format mismatch'); process.exit(1); }
console.log('PASS');
