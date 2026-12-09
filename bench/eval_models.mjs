// Comparative evaluation across every converted model present, in the runtime that will serve them.
//
// Usage: THREADS=6 WASM_DIR=vendor/ort-custom node bench/eval_models.mjs [--all | <dir> ...]
//        writes bench/eval_models.json and prints a table
//
// Why this exists alongside compare_models.mjs: that script compares two Qwen-shaped models by building
// past_key_values feeds by hand at Qwen2.5's KV shape, so it cannot score Gemma, Llama, LFM3 or a hybrid
// Qwen3.5. This one drives src/engine.mjs instead, which reads the cache layout off the session, so it
// works for every family -- full attention, linear attention and short convolutions alike.
//
// Why bits per byte and not just cross-entropy per token: CE/token is only comparable between models that
// share a tokenizer. Gemma's tokenizer splits this text into different pieces than Qwen's, and a model
// whose tokenizer produces fewer, longer tokens pays more cross-entropy on each one while predicting the
// same text equally well. Bits per byte divides the total surprisal by the *text*, which is identical for
// every model, so it is comparable across families. CE/token is kept because it is comparable within a
// family and it is what section 6d reports.
import fs from 'fs';
import { hookWasmMemory, heapMB, createEngine } from '../src/engine.mjs';
hookWasmMemory();
const ort = await import('onnxruntime-web');
const { Tokenizer } = await import('@huggingface/tokenizers');
ort.env.wasm.numThreads = Number(process.env.THREADS || 6);
if (process.env.WASM_DIR) {
  const at = f => new URL(`${process.env.WASM_DIR.replace(/\/$/, '')}/${f}`, `file://${process.cwd()}/`).href;
  ort.env.wasm.wasmPaths = { mjs: at('ort-wasm-simd-threaded.mjs'), wasm: at('ort-wasm-simd-threaded.wasm') };
}
ort.env.logLevel = 'error';

// The same three passages compare_models.mjs uses, so numbers stay continuous with FINDINGS 6d.
const PASSAGES = {
  prose:
    'The sky appears blue because molecules in the air scatter short-wavelength light more strongly than ' +
    'long-wavelength light. This is Rayleigh scattering, and it is why the sun looks red at sunset: the ' +
    'light travels through more atmosphere, so more of the blue has been scattered away before it reaches you.',
  code:
    'def binary_search(items, target):\n' +
    '    low, high = 0, len(items) - 1\n' +
    '    while low <= high:\n' +
    '        mid = (low + high) // 2\n' +
    '        if items[mid] == target:\n' +
    '            return mid\n' +
    '        if items[mid] < target:\n' +
    '            low = mid + 1\n' +
    '        else:\n' +
    '            high = mid - 1\n' +
    '    return -1\n',
  technical:
    'A WebAssembly module addresses memory through a 32-bit index space, so a single instance can address ' +
    'at most four gigabytes. Weights held in the heap therefore compete directly with activations and the ' +
    'key-value cache, and a model that fits at load can still fail part-way through a long conversation.',
};
const BYTES = Object.fromEntries(Object.entries(PASSAGES).map(([k, v]) => [k, Buffer.byteLength(v, 'utf8')]));
const LN2 = Math.log(2);

const logSumExp = v => {
  let max = -Infinity;
  for (let i = 0; i < v.length; i++) if (v[i] > max) max = v[i];
  let s = 0;
  for (let i = 0; i < v.length; i++) s += Math.exp(v[i] - max);
  return Math.log(s) + max;
};

function load(dir) {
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
  return { tok, config, model: new Uint8Array(fs.readFileSync(`${dir}/model.onnx`)), data };
}

async function scoreModel(dir) {
  const { tok, config, model, data } = load(dir);
  const eng = await createEngine(ort, tok, { model, data, ep: 'wasm', config, maxContext: 8192, keepLogits: true });
  const out = {};
  for (const [name, text] of Object.entries(PASSAGES)) {
    eng.reset();
    const ids = Array.from(tok.encode(text).ids ?? tok.encode(text));
    let nll = 0, correct = 0, n = 0;
    // Teacher forcing: feed the true token, score the distribution it produced for the next one.
    for (let t = 0; t + 1 < ids.length; t++) {
      const { logits } = await eng.step([ids[t]]);
      if (!logits) throw new Error('engine returned no logits; keepLogits must be set');
      const tgt = ids[t + 1];
      nll += logSumExp(logits) - logits[tgt];
      let arg = 0;
      for (let i = 1; i < logits.length; i++) if (logits[i] > logits[arg]) arg = i;
      if (arg === tgt) correct++;
      n++;
    }
    out[name] = { tokens: ids.length, scored: n, ce: nll / n, ppl: Math.exp(nll / n),
                  top1: correct / n, bpb: nll / LN2 / BYTES[name] };
  }
  eng.reset();
  const meta = { layers: eng.layers, hybrid: !!eng.hybrid, family: eng.family, heap: heapMB() };
  await eng.dispose?.();
  return { scores: out, meta };
}

let dirs = process.argv.slice(2).filter(a => a !== '--all');
if (!dirs.length) {
  dirs = fs.readdirSync('.').filter(d => /^model(-|$)/.test(d) && fs.existsSync(`${d}/model.onnx`)
                                      && fs.existsSync(`${d}/config.json`)).sort();
}
console.log(`evaluating ${dirs.length} model(s): ${dirs.join(', ')}\n`);

const results = [];
for (const dir of dirs) {
  process.stdout.write(`scoring ${dir} ... `);
  const t0 = Date.now();
  try {
    const r = await scoreModel(dir);
    results.push({ dir, ...r });
    console.log(`${((Date.now() - t0) / 1000).toFixed(1)}s  bpb ${Object.values(r.scores)
      .reduce((a, s) => a + s.bpb, 0) / 3} `.replace(/(\d\.\d{3})\d+/, '$1'));
  } catch (e) {
    console.log(`FAILED: ${e?.message || e}`);
    results.push({ dir, error: String(e?.message || e) });
  }
}

const ok = results.filter(r => !r.error);
const names = Object.keys(PASSAGES);
const meanBpb = r => names.reduce((a, p) => a + r.scores[p].bpb, 0) / names.length;
const meanCe = r => names.reduce((a, p) => a + r.scores[p].ce, 0) / names.length;
ok.sort((a, b) => meanBpb(a) - meanBpb(b));

console.log('\nbits per byte (lower is better; comparable across tokenizers)\n');
console.log('model'.padEnd(24) + names.map(n => n.padStart(10)).join('') + 'mean'.padStart(10) + 'mean CE'.padStart(10));
for (const r of ok) {
  console.log(r.dir.padEnd(24) + names.map(p => r.scores[p].bpb.toFixed(3).padStart(10)).join('')
              + meanBpb(r).toFixed(3).padStart(10) + meanCe(r).toFixed(3).padStart(10));
}
console.log('\ntokens each tokenizer used for the same text (why CE/token is not comparable across families)\n');
console.log('model'.padEnd(24) + names.map(n => n.padStart(10)).join(''));
for (const r of ok) console.log(r.dir.padEnd(24) + names.map(p => String(r.scores[p].tokens).padStart(10)).join(''));
for (const r of results.filter(r => r.error)) console.log(`\n${r.dir}: FAILED ${r.error}`);

fs.writeFileSync('bench/eval_models.json', JSON.stringify({
  note: 'bench/eval_models.mjs; bits per byte is comparable across tokenizers, CE/token only within a family',
  passageBytes: BYTES, threads: ort.env.wasm.numThreads, wasmDir: process.env.WASM_DIR ?? 'installed',
  results: results.map(r => r.error ? { dir: r.dir, error: r.error }
    : { dir: r.dir, meta: r.meta, scores: r.scores, meanBpb: meanBpb(r), meanCe: meanCe(r) }),
}, null, 2) + '\n');
console.log('\nwrote bench/eval_models.json');
