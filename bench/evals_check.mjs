// Do the browser engine's answers match the ones bench/evals.py scored on native onnxruntime?
//
// bench/evals.py measures answer quality on native onnxruntime (fast enough for ~1,500 items a model). The
// browser runs the same converted files through the custom WASM kernel, which keeps fp32 activations where
// native CPU quantizes them to int8, so a near-tie can go the other way. This replays a slice of the same
// prompts through createEngine on the WASM EP and counts how many answers come out the same:
// multiple choice by the letter chosen after the same "The answer is" prefix, squad by the answer text, gsm8k by the final number.
//
// Usage:
//   python bench/evals.py --model model-gemma-3-1b --slice 40 --out cache/evals/slice-gemma-3-1b.json
//   THREADS=6 node bench/evals_check.mjs model-gemma-3-1b cache/evals/slice-gemma-3-1b.json refs/evals/gemma-3-1b.json [--gen 10]
// --gen caps the generated tasks (gsm8k, squad) at N items each, since WASM decode is the slow part.
import fs from 'fs';
import { hookWasmMemory, createEngine } from '../src/engine.mjs';
hookWasmMemory();
const ort = await import('onnxruntime-web');
const { Tokenizer } = await import('@huggingface/tokenizers');
ort.env.wasm.numThreads = Number(process.env.THREADS || 6);
if (process.env.WASM_DIR) {
  const at = f => new URL(`${process.env.WASM_DIR.replace(/\/$/, '')}/${f}`, `file://${process.cwd()}/`).href;
  ort.env.wasm.wasmPaths = { mjs: at('ort-wasm-simd-threaded.mjs'), wasm: at('ort-wasm-simd-threaded.wasm') };
}
ort.env.logLevel = 'error';
const args = process.argv.slice(2);
const [dir, slicePath, resPath] = args.filter(x => !x.startsWith('--'));
const gi = args.indexOf('--gen'), genCap = gi >= 0 ? Number(args[gi + 1]) : Infinity;
if (!resPath) { console.error('usage: node bench/evals_check.mjs <modelDir> <slice.json> <results.json> [--gen N]'); process.exit(2); }
const slice = JSON.parse(fs.readFileSync(slicePath));
const res = JSON.parse(fs.readFileSync(resPath));
const tok = new Tokenizer(JSON.parse(fs.readFileSync(`${dir}/tokenizer.json`)), JSON.parse(fs.readFileSync(`${dir}/tokenizer_config.json`)));
const man = JSON.parse(fs.readFileSync(`${dir}/model.json`));
const data = man.externalData.map(path => ({ path, data: new Uint8Array(fs.readFileSync(`${dir}/${path}`)) }));
const eng = await createEngine(ort, tok, { model: new Uint8Array(fs.readFileSync(`${dir}/model.onnx`)), data,
  ep: 'wasm', config: JSON.parse(fs.readFileSync(`${dir}/config.json`)), maxContext: 2048 });
const EOS = new Set(slice.eos);
const LETTERS = 'ABCDE';

// The same extraction as gsm_pred() in bench/evals.py.
const NUM = String.raw`-?\$?\d[\d,]*(?:\.\d+)?`;
function gsmPred(text) {
  const m = [...text.matchAll(new RegExp(String.raw`answer\s*(?:is)?\s*[:=]?\s*\**\s*(${NUM})`, 'gi'))].map(x => x[1]);
  const nums = m.length ? m : (text.match(new RegExp(NUM, 'g')) || []);
  return nums.length ? nums.at(-1).replaceAll(',', '').replaceAll('$', '').replace(/\.$/, '') : null;
}

const tally = {}, diffs = [];
const seen = {};
const t0 = Date.now();
for (const it of slice.items) {
  const native = res.tasks[it.task]?.items.find(x => x.i === it.i);
  if (!native) continue;
  if (!it.nopt && (seen[it.task] = (seen[it.task] || 0) + 1) > genCap) continue;
  eng.reset();
  let got;
  if (it.nopt) {
    await eng.step(it.ids);
    const { next } = await eng.step(slice.mc_prefix, lg => {
      let best = 0, bv = -Infinity;
      for (let k = 0; k < it.nopt; k++) {
        const v = Math.max(...slice.letter_ids[k].map(t => lg[t]));
        if (v > bv) { bv = v; best = k; }
      }
      return best;
    });
    got = LETTERS[next];
  } else {
    const out = [];
    let { next } = await eng.step(it.ids);
    while (!EOS.has(next) && out.length < slice.max_new[it.task]) {
      out.push(next);
      ({ next } = await eng.step([next]));
    }
    const text = tok.decode(out);
    got = it.task === 'gsm8k' ? gsmPred(text) : text.trim().split('\n')[0];
  }
  const t = tally[it.task] ??= { n: 0, same: 0 };
  t.n++;
  if (got === native.pred) t.same++;
  else diffs.push(`${it.task} #${it.i}: browser ${JSON.stringify(got)} vs native ${JSON.stringify(native.pred)}`);
}
diffs.forEach(d => console.log(`  differs, ${d}`));
const n = Object.values(tally).reduce((s, t) => s + t.n, 0), same = Object.values(tally).reduce((s, t) => s + t.same, 0);
console.log(`${res.model}: ` + Object.entries(tally).map(([k, t]) => `${k} ${t.same}/${t.n}`).join(', ') +
  `; ${same}/${n} answers match native onnxruntime, ${((Date.now() - t0) / 1000).toFixed(0)}s`);
