// Quality gate for the WASM CPU path: does the custom MatMulNBits kernel preserve the output
// *distribution*, not merely the greedy argmax?
//
// Greedy-token matching is a weak signal. The argmax can survive a badly degraded distribution, and it
// only probes one path through one prompt. FINDINGS.md section 2 rejected the DynamicQuantizeMatMul
// rewrite on exactly this basis: it still produced fluent-looking text while top-1 agreement fell to
// 0.594 and mean KL rose to 1.02. So score the same way here.
//
// Two comparisons, because they fail differently:
//   vs-stock      custom kernel against the stock npm artifact, same model, same inputs. Both are fp32
//                 and differ only in accumulation order, so agreement should be near-perfect. This
//                 isolates the kernel: any real defect in it shows up here and nowhere else.
//   vs-reference  against the exact fp32 reference logits dumped by
//                 `tools/verify.py --dump-ref`. This scores model quantization + kernel together, and is
//                 comparable to the numbers in FINDINGS.md section 2.
//
// Usage:
//   python3 tools/verify.py --dump-ref cache/refdump          # once
//   node bench/quality.mjs model cache/refdump                # scores whatever artifact is installed
//   node bench/quality.mjs model cache/refdump --save out.json # record it for a stock/custom diff
//   node bench/quality.mjs --compare stock.json custom.json    # diff two recordings
import fs from 'fs';

const argv = process.argv.slice(2);

if (argv[0] === '--compare') {
  const a = JSON.parse(fs.readFileSync(argv[1], 'utf8'));
  const b = JSON.parse(fs.readFileSync(argv[2], 'utf8'));
  const n = Math.min(a.argmax.length, b.argmax.length);
  let same = 0;
  let maxAbs = 0;
  let sumAbs = 0;
  for (let i = 0; i < n; i++) {
    if (a.argmax[i] === b.argmax[i]) same++;
    const d = Math.abs(a.topLogit[i] - b.topLogit[i]);
    maxAbs = Math.max(maxAbs, d);
    sumAbs += d;
  }
  console.log(`comparing ${argv[1]} vs ${argv[2]}`);
  console.log(`  positions            ${n}`);
  console.log(`  argmax agreement     ${(same / n).toFixed(4)}  (${same}/${n})`);
  console.log(`  top-logit |delta|    max ${maxAbs.toExponential(3)}, mean ${(sumAbs / n).toExponential(3)}`);
  console.log(`  symmetric KL         ${a.klVsRef !== undefined && b.klVsRef !== undefined
    ? `ref-KL ${a.klVsRef.toExponential(3)} -> ${b.klVsRef.toExponential(3)}` : 'n/a'}`);
  process.exit(same === n ? 0 : 1);
}

const [dir = 'model', dumpPath = 'cache/refdump'] = argv.filter(x => !x.startsWith('--'));
const saveIdx = argv.indexOf('--save');
const savePath = saveIdx >= 0 ? argv[saveIdx + 1] : '';

const meta = JSON.parse(fs.readFileSync(`${dumpPath}.json`, 'utf8'));
const refBuf = fs.readFileSync(`${dumpPath}.bin`);
const refLogits = new Float32Array(refBuf.buffer, refBuf.byteOffset, refBuf.length / 4);
const { seq, prompt_len: promptLen, positions, vocab } = meta;
if (refLogits.length !== positions * vocab) {
  throw new Error(`reference dump is ${refLogits.length} floats, expected ${positions * vocab}`);
}

const ort = await import('onnxruntime-web');
ort.env.wasm.numThreads = Number(process.env.THREADS || 1);
ort.env.logLevel = 'warning';

const L = 28, KVH = 2, HD = 128;
const sess = await ort.InferenceSession.create(new Uint8Array(fs.readFileSync(`${dir}/model.onnx`)), {
  executionProviders: ['wasm'],
  externalData: [{ path: 'model.onnx_data', data: new Uint8Array(fs.readFileSync(`${dir}/model.onnx_data`)) }],
});

// Teacher-force the whole reference sequence in one pass, exactly as tools/verify.py's forced() does,
// then score positions promptLen-1 .. end-1, which are the ones the reference dump covers.
const feed = {
  input_ids: new ort.Tensor('int64', BigInt64Array.from(seq.map(BigInt)), [1, seq.length]),
  attention_mask: new ort.Tensor('int64', new BigInt64Array(seq.length).fill(1n), [1, seq.length]),
  position_ids: new ort.Tensor('int64', BigInt64Array.from(seq.map((_, i) => BigInt(i))), [1, seq.length]),
};
for (let i = 0; i < L; i++) {
  feed[`past_key_values.${i}.key`] = new ort.Tensor('float32', new Float32Array(0), [1, KVH, 0, HD]);
  feed[`past_key_values.${i}.value`] = new ort.Tensor('float32', new Float32Array(0), [1, KVH, 0, HD]);
}
const out = await sess.run(feed);
const got = out.logits.data;
const V = out.logits.dims[2];
if (V !== vocab) throw new Error(`vocab mismatch: model ${V}, reference ${vocab}`);

// log-softmax in float64, so the metric itself does not lose precision.
function logSoftmax(src, off, n) {
  let max = -Infinity;
  for (let i = 0; i < n; i++) if (src[off + i] > max) max = src[off + i];
  let sum = 0;
  const ls = new Float64Array(n);
  for (let i = 0; i < n; i++) { const e = Math.exp(src[off + i] - max); ls[i] = e; sum += e; }
  const logSum = Math.log(sum) + max;
  for (let i = 0; i < n; i++) ls[i] = src[off + i] - logSum;
  return ls;
}

let top1 = 0, klSum = 0, maxAbsLogit = 0;
const argmax = [], topLogit = [];
for (let t = 0; t < positions; t++) {
  const refOff = t * vocab;
  const gotOff = (promptLen - 1 + t) * V;
  const lr = logSoftmax(refLogits, refOff, vocab);
  const lg = logSoftmax(got, gotOff, V);
  let ar = 0, ag = 0, kl = 0;
  for (let i = 0; i < vocab; i++) {
    if (lr[i] > lr[ar]) ar = i;
    if (lg[i] > lg[ag]) ag = i;
    kl += Math.exp(lr[i]) * (lr[i] - lg[i]);
    const d = Math.abs(refLogits[refOff + i] - got[gotOff + i]);
    if (d > maxAbsLogit) maxAbsLogit = d;
  }
  if (ar === ag) top1++;
  klSum += kl;
  argmax.push(ag);
  topLogit.push(got[gotOff + ag]);
}

const top1Rate = top1 / positions;
const meanKL = klSum / positions;
console.log(`model            ${dir}`);
console.log(`reference        ${dumpPath} (${positions} teacher-forced positions, vocab ${vocab})`);
console.log(`threads          ${ort.env.wasm.numThreads}`);
console.log(`top-1 agreement  ${top1Rate.toFixed(4)}   (${top1}/${positions})`);
console.log(`mean KL          ${meanKL.toExponential(4)}`);
console.log(`max |logit diff| ${maxAbsLogit.toExponential(4)}`);

// FINDINGS.md section 2: the shipped model scores top-1 1.000 / KL 0.0002 natively; the rejected
// DynamicQuantizeMatMul rewrite scored 0.594 / 1.0161. Anything near the latter is garbage.
const ok = top1Rate >= 0.99 && meanKL < 0.01;
console.log(`verdict          ${ok ? 'PASS' : 'FAIL'}  (need top-1 >= 0.99 and mean KL < 0.01)`);

if (savePath) {
  fs.writeFileSync(savePath, JSON.stringify({
    dir, positions, vocab, threads: ort.env.wasm.numThreads,
    top1: top1Rate, klVsRef: meanKL, maxAbsLogit, argmax, topLogit,
  }));
  console.log(`wrote ${savePath}`);
}
process.exit(ok ? 0 : 1);
