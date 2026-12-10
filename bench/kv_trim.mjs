// Does KV-cache trimming actually preserve behaviour, and where does it start to hurt?
//
// Three checks, in increasing severity, after a check of the re-rotation itself:
//
//   negative  The same check against a deliberately wrong RoPE base, which must FAIL. Without this, a
//             rotation check that cannot discriminate -- one comparing something against itself -- passes
//             just as happily as a correct one. `--negative` is therefore how you trust `--rotation`, and
//             it is what to run first when adding a RoPE schedule of your own.
//
//   rotation  Prefill, trim, and compare the layer-0 keys with a fresh prefill of exactly the kept tokens.
//             Layer-0 keys depend only on token and position, so the re-rotated cache must reproduce them
//             to float rounding. This is what catches a wrong RoPE frequency (per-layer bases in Gemma 3,
//             llama3 scaling in Llama 3.x). `--rotation` runs only this check, for any model.
//
//   noop      Trim with a window large enough to keep everything. Must be bit-identical to not trimming:
//             this validates the slicing itself, separately from any question about lost context.
//   recall    State a fact, pad the conversation until a trim discards the middle, then ask for the fact.
//             Run with and without trimming so "the model forgot" can be told apart from "trimming broke
//             it" -- a 1.5B model fails recall sometimes even with the full cache, so the no-trim arm is
//             the control, not an assumption.
//   fluency   After a trim, does generation stay coherent, or collapse into repetition? Measured as the
//             ratio of distinct 4-grams, which drops sharply when a model degenerates.
//
// Usage: THREADS=6 node bench/kv_trim.mjs [modelDir] [--rotation | --negative]
import fs from 'fs';
import { hookWasmMemory, heapMB, createEngine } from '../src/engine.mjs';

hookWasmMemory();
const ort = await import('onnxruntime-web');
ort.env.wasm.numThreads = Number(process.env.THREADS || 1);
ort.env.logLevel = 'error';

const args = process.argv.slice(2);
const dir = args.find(a => !a.startsWith('--')) || 'model';
const rotationOnly = args.includes('--rotation');
const negative = args.includes('--negative');
const { Tokenizer } = await import('@huggingface/tokenizers');
const tok = new Tokenizer(
  JSON.parse(fs.readFileSync(`${dir}/tokenizer.json`)),
  JSON.parse(fs.readFileSync(`${dir}/tokenizer_config.json`)),
);

async function engine(opts = {}) {
  const model = new Uint8Array(fs.readFileSync(`${dir}/model.onnx`));
  const data = fs.existsSync(`${dir}/model.json`)
    ? JSON.parse(fs.readFileSync(`${dir}/model.json`)).externalData.map(path => ({ path, data: new Uint8Array(fs.readFileSync(`${dir}/${path}`)) }))
    : new Uint8Array(fs.readFileSync(`${dir}/model.onnx_data`));
  const config = fs.existsSync(`${dir}/config.json`) ? JSON.parse(fs.readFileSync(`${dir}/config.json`)) : null;
  return createEngine(ort, tok, { model, data, ep: 'wasm', config, ...opts });
}

// ---------------------------------------------------------------- 0. the re-rotation itself
async function rotationCheck(e) {
  if (!e.canTrim) return { verdict: `n/a (${e.trimBlocked})`, ok: true };
  const ids = Array.from(tok.encode('The quick brown fox jumps over the lazy dog while the band plays on. '.repeat(6),
    { add_special_tokens: false }).ids);
  const sink = 4, recent = 24, name = 'past_key_values.0.key';
  const keys = async () => { const t = e.cacheTensor(name); return Float32Array.from(t.location === 'gpu-buffer' ? await t.getData() : t.data); };
  e.reset(); await e.step(ids); await e.trimKV({ sink, recent });
  const trimmed = await keys();
  e.reset(); await e.step([...ids.slice(0, sink), ...ids.slice(-recent)]);
  const fresh = await keys();
  e.reset();
  let maxAbs = 0, maxRef = 0;
  for (let i = 0; i < fresh.length; i++) { maxAbs = Math.max(maxAbs, Math.abs(trimmed[i] - fresh[i])); maxRef = Math.max(maxRef, Math.abs(fresh[i])); }
  const rel = maxAbs / maxRef, ok = trimmed.length === fresh.length && rel < 1e-3;
  return { verdict: `${ids.length} tokens -> ${sink}+${recent}, layer-0 keys vs fresh prefill: max rel err ${rel.toExponential(2)} ${ok ? 'ok' : 'FAIL'}`, ok, rel };
}

function distinctNgramRatio(ids, n = 4) {
  if (ids.length < n) return 1;
  const seen = new Set();
  for (let i = 0; i + n <= ids.length; i++) seen.add(ids.slice(i, i + n).join(','));
  return seen.size / (ids.length - n + 1);
}

/**
 * The same config with a RoPE base that is wrong on purpose, for --negative.
 *
 * A model with per-layer-type bases (Gemma 3: 10,000 on sliding layers, 1,000,000 on global ones) is
 * broken by giving the sliding layers the global base, which is the control recorded in FINDINGS 10 and
 * the realistic mistake -- reading one base from config.json and using it everywhere. A model with a
 * single flat base is broken by scaling it, since there is no second base to confuse it with.
 */
function wrongRope(cfg) {
  const c = structuredClone(cfg);
  const t = c.text_config ?? c;
  const rp = t.rope_parameters;
  if (rp && typeof rp === 'object' && rp.sliding_attention && rp.full_attention) {
    rp.sliding_attention.rope_theta = rp.full_attention.rope_theta;
    return { cfg: c, how: `sliding base set to the global ${rp.full_attention.rope_theta}` };
  }
  const base = rp?.rope_theta ?? t.rope_theta;
  if (base == null) return null;
  // Divided, not multiplied. inv[j] = theta^(-2j/headDim), so inv[0] is 1 whatever theta is and a larger
  // theta shrinks every other frequency -- raising it makes the angles, and so the error, smaller. The
  // wrong direction for a control that needs to be unmistakable.
  const spoiled = base / 100;
  if (rp?.rope_theta != null) rp.rope_theta = spoiled;
  if (t.rope_theta != null) t.rope_theta = spoiled;
  return { cfg: c, how: `base ${base} scaled to ${spoiled}` };
}

if (negative) {
  const cfg = fs.existsSync(`${dir}/config.json`) ? JSON.parse(fs.readFileSync(`${dir}/config.json`)) : null;
  const w = cfg && wrongRope(cfg);
  if (!w) { console.log('negative  n/a (no RoPE base in config.json to spoil)'); process.exit(0); }
  const e = await engine({ config: w.cfg });
  if (!e.canTrim) { console.log(`negative  n/a (${e.trimBlocked})`); await e.dispose(); process.exit(0); }
  const r = await rotationCheck(e);
  await e.dispose();
  // The check has to FAIL here, judged by its own bar (rel < 1e-3) rather than by a second threshold
  // invented for this mode. Passing would mean --rotation is blind and proves nothing.
  const discriminates = !r.ok;
  console.log(`negative        ${w.how}`);
  console.log(`                max rel err ${r.rel.toExponential(2)}, ${Math.round(r.rel / 1e-3)}x the ` +
    `1e-3 bar -- ` + (discriminates ? 'the check correctly FAILS, so --rotation discriminates'
                                    : 'PROBLEM: the check passed on a wrong base and proves nothing'));
  process.exit(discriminates ? 0 : 1);
}

const eng = await engine();
console.log(`loaded ${dir}, heap ${heapMB()} MB, threads ${ort.env.wasm.numThreads}\n`);
// One RESULT line per model, for bench/kv_trim_all.sh. Shape and dtype come off the session rather than
// config.json, because the session is what trimKV actually has to slice.
// The first KV tensor, which is not always layer 0: a hybrid's early layers are linear attention or
// convolution and carry no KV at all (Qwen3.5's first full-attention layer is 3, LFM3's is 2). Reported
// for refused models too -- the shape is a fact about the model either way.
let kv0 = null;
for (let i = 0; i < eng.layers && !kv0; i++) kv0 = eng.cacheTensor(`past_key_values.${i}.key`) ?? null;
const res = { model: dir, layers: eng.layers, hybrid: eng.hybrid, kvDtype: eng.kvDtype,
              kvHeads: kv0?.dims[1] ?? null, headDim: kv0?.dims[3] ?? null,
              canTrim: eng.canTrim, trimBlocked: eng.trimBlocked };
const emit = () => console.log(`RESULT ${JSON.stringify(res)}`);
const rot = await rotationCheck(eng);
console.log(`rotation        ${rot.verdict}`);
res.rotationRelErr = rot.rel ?? null;
if (rotationOnly) { emit(); process.exit(rot.ok ? 0 : 1); }

// A model that cannot trim has nothing left to check: the remaining sections all call trimKV, which
// refuses by design. Report the refusal as the result rather than crashing on it -- a model moving from
// refused to trimmable (or the reverse) without the reason changing is itself a regression.
if (!eng.canTrim) {
  console.log(`\nno trim path    ${eng.trimBlocked}`);
  console.log(`   -> sections 1-3 do not apply; reset() is the only way to continue past maxContext.`);
  emit();
  await eng.dispose();
  process.exit(0);
}

// ---------------------------------------------------------------- 1. no-op trim
// A window that already covers the whole cache must drop nothing and touch nothing.
// The prompt is re-encoded with this model's own tokenizer rather than taken as ids: reference.json's
// ids are Qwen's, and feeding them to a 128k-vocab Llama is an out-of-bounds Gather, not a test. For
// Qwen the round-trip reproduces prompt_ids exactly, so the published 1.5B numbers are unchanged.
const ref = JSON.parse(fs.readFileSync('refs/reference.json'));
const promptIds = Array.from(tok.encode(ref.prompt, { add_special_tokens: false }).ids);
eng.reset();
await eng.step(promptIds);
const before = eng.cacheLen;
const droppedNoop = await eng.trimKV({ sink: 4096, recent: 4096 });
const noopHeld = eng.cacheLen === before;
console.log(`no-op trim      cache ${before} -> ${eng.cacheLen}, dropped ${droppedNoop} ` +
  `${droppedNoop === 0 && eng.cacheLen === before ? 'ok' : 'FAIL'}`);

// A real trim: the cache must shrink, positions renumber, and generation must continue without the
// rotary Gather going out of bounds (which is what an un-renumbered position_ids causes).
eng.reset();
await eng.step(promptIds);
const dropped = await eng.trimKV({ sink: 4, recent: 8 });
let continued = 'FAIL';
try {
  const g = await eng.generate([promptIds[promptIds.length - 1]], 8);
  continued = g.tokens.length === 8 ? 'ok' : 'FAIL';
} catch (e) {
  continued = `FAIL (${String(e.message).slice(0, 70)})`;
}
const trimmedTo = eng.cacheLen;
console.log(`real trim       cache ${before} -> ${eng.cacheLen} (dropped ${dropped}), ` +
  `ctx renumbered to ${eng.ctx}; generation after trim ${continued}`);

// ---------------------------------------------------------------- 2. recall, with and without trimming
const FACT = 'My access code is 4471 and my project is called Lantern.';
const FILLER = [
  'Explain in two sentences why the sky is blue.',
  'Now explain it to a five year old.',
  'What is Rayleigh scattering, briefly?',
  'How does that differ from Mie scattering?',
  'Why are sunsets red?',
  'Does the same effect happen underwater?',
];
const ASK = 'What is my access code, and what is my project called?';

async function recallRun(trim) {
  // One session at a time: each holds ~1.15 GB of weights and the wasm32 address space is 4 GiB.
  const e = await engine(trim ? { autoTrim: true, sinkTokens: 32, recentTokens: 256, trimAt: 320 } : {});
  e.reset();
  await e.chatTurn(FACT, 24);
  for (const q of FILLER) await e.chatTurn(q, 48);
  const r = await e.chatTurn(ASK, 48);
  const out = { text: r.text, ctx: e.ctx, cacheLen: e.cacheLen, heap: heapMB() };
  await e.dispose();
  return out;
}

await eng.dispose();
const noTrim = await recallRun(false);
const withTrim = await recallRun(true);
const hit = t => /4471/.test(t) && /Lantern/i.test(t);

console.log(`\nrecall (control, no trim)   cache ${noTrim.cacheLen}, ctx ${noTrim.ctx}, heap ${noTrim.heap} MB`);
console.log(`   ${hit(noTrim.text) ? 'RECALLED' : 'forgot  '}  ${noTrim.text.replace(/\n/g, ' ').slice(0, 120)}`);
console.log(`recall (trimmed)            cache ${withTrim.cacheLen}, ctx ${withTrim.ctx}, heap ${withTrim.heap} MB`);
console.log(`   ${hit(withTrim.text) ? 'RECALLED' : 'forgot  '}  ${withTrim.text.replace(/\n/g, ' ').slice(0, 120)}`);
console.log(`   -> the fact was stated before the trim point, so "forgot" here is expected;`);
console.log(`      what matters is that the reply stays coherent rather than degenerating.`);

// ---------------------------------------------------------------- 3. fluency after a trim
const e3 = await engine({ autoTrim: true, sinkTokens: 32, recentTokens: 192, trimAt: 256 });
e3.reset();
let lastIds = [];
for (let i = 0; i < 6; i++) {
  const ids = [];
  await e3.chatTurn(FILLER[i % FILLER.length], 64, t => ids.push(t));
  lastIds = ids;
}
const ratio = distinctNgramRatio(lastIds);
const fluent = ratio > 0.6;
console.log(`\nfluency after trims  cache ${e3.cacheLen}, distinct 4-gram ratio ${ratio.toFixed(3)} ` +
  `${fluent ? 'ok' : 'DEGENERATE'} (need > 0.6)`);
console.log(`   ${tok.decode(lastIds).replace(/\n/g, ' ').slice(0, 160)}`);

console.log(`\nfinal heap ${heapMB()} MB`);
// Read from values captured while the engine was live: eng was disposed before the recall runs below.
Object.assign(res, { noopHeld: droppedNoop === 0 && noopHeld, prefill: before, trimmedTo,
                     generatedAfterTrim: continued === 'ok', fluency: Number(ratio.toFixed(3)),
                     recalledControl: hit(noTrim.text), recalledTrimmed: hit(withTrim.text),
                     heapMB: heapMB() });
emit();
process.exit(rot.ok && droppedNoop === 0 && continued === 'ok' && fluent ? 0 : 1);
