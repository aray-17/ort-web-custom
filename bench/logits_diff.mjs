// Isolate the custom kernel: run one teacher-forced pass and dump every logit, so the stock artifact and
// the custom one can be compared directly on identical input.
//
// This is the sharpest test of the kernel alone. Stock and custom compute the same fp32 mathematics and
// differ only in accumulation order, so their logits should agree to within float32 rounding. Quantization
// error, model conversion and prompt choice all cancel out, because both sides carry them equally. If the
// kernel corrupts anything -- a nibble order, a zero point, a partial tile, a threading race -- it shows
// here as a large divergence, with no reference model needed.
//
// Usage:
//   custom/install.sh restore  && node bench/logits_diff.mjs model /tmp/stock.bin
//   custom/install.sh vendor/ort-custom && node bench/logits_diff.mjs model /tmp/custom.bin
//   node bench/logits_diff.mjs --compare /tmp/stock.bin /tmp/custom.bin
import fs from 'fs';

const argv = process.argv.slice(2);

if (argv[0] === '--compare') {
  const [pa, pb] = [argv[1], argv[2]];
  const ba = fs.readFileSync(pa), bb = fs.readFileSync(pb);
  if (ba.length !== bb.length) throw new Error(`size mismatch: ${ba.length} vs ${bb.length}`);
  const A = new Float32Array(ba.buffer, ba.byteOffset, ba.length / 4);
  const B = new Float32Array(bb.buffer, bb.byteOffset, bb.length / 4);
  const meta = JSON.parse(fs.readFileSync(pa + '.json', 'utf8'));
  const { positions, vocab } = meta;

  let maxAbs = 0, sumAbs = 0, maxRel = 0, argmaxSame = 0;
  let worst = null;
  for (let t = 0; t < positions; t++) {
    const off = t * vocab;
    let aArg = 0, bArg = 0, posMax = 0, posScale = 0;
    for (let i = 0; i < vocab; i++) {
      if (A[off + i] > A[off + aArg]) aArg = i;
      if (B[off + i] > B[off + bArg]) bArg = i;
      const d = Math.abs(A[off + i] - B[off + i]);
      sumAbs += d;
      if (d > maxAbs) { maxAbs = d; worst = { t, i, a: A[off + i], b: B[off + i] }; }
      if (d > posMax) posMax = d;
    }
    // Scale the position's largest error by that position's largest logit. Dividing per element would
    // report a huge ratio for logits near zero, where a 1e-5 absolute difference is meaningless.
    for (let i = 0; i < vocab; i++) posScale = Math.max(posScale, Math.abs(A[off + i]));
    if (posScale > 0) maxRel = Math.max(maxRel, posMax / posScale);
    if (aArg === bArg) argmaxSame++;
  }
  const n = positions * vocab;
  console.log(`compared ${pa} vs ${pb}`);
  console.log(`  logits             ${positions} positions x ${vocab} vocab = ${n.toLocaleString()} values`);
  console.log(`  argmax agreement   ${(argmaxSame / positions).toFixed(4)}  (${argmaxSame}/${positions})`);
  console.log(`  max |diff|         ${maxAbs.toExponential(4)}`);
  console.log(`  mean |diff|        ${(sumAbs / n).toExponential(4)}`);
  console.log(`  max rel diff       ${maxRel.toExponential(4)}  (per position, against that position's peak logit)`);
  if (worst) console.log(`  worst at pos ${worst.t} token ${worst.i}: ${worst.a} vs ${worst.b}`);
  // Two fp32 summation orders over K up to 8960 should stay far under 1e-2 absolute on logits of order 10.
  const ok = argmaxSame === positions && maxAbs < 1e-2;
  console.log(`  verdict            ${ok ? 'PASS' : 'FAIL'} (need identical argmax everywhere and max |diff| < 1e-2)`);
  process.exit(ok ? 0 : 1);
}

const [dir = 'model', outPath = '/tmp/logits.bin'] = argv.filter(x => !x.startsWith('--'));

const ort = await import('onnxruntime-web');
ort.env.wasm.numThreads = Number(process.env.THREADS || 1);
ort.env.logLevel = 'warning';

const ref = JSON.parse(fs.readFileSync('refs/reference.json', 'utf8'));
const seq = [...ref.prompt_ids, ...ref.tokens];           // prompt plus the 32 reference continuations
const promptLen = ref.prompt_ids.length;

const L = 28, KVH = 2, HD = 128;
const sess = await ort.InferenceSession.create(new Uint8Array(fs.readFileSync(`${dir}/model.onnx`)), {
  executionProviders: ['wasm'],
  externalData: [{ path: 'model.onnx_data', data: new Uint8Array(fs.readFileSync(`${dir}/model.onnx_data`)) }],
});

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
const V = out.logits.dims[2];
const positions = seq.length - promptLen + 1;             // scored positions: promptLen-1 .. end-1
const slice = new Float32Array(positions * V);
for (let t = 0; t < positions; t++) {
  const src = (promptLen - 1 + t) * V;
  slice.set(out.logits.data.subarray(src, src + V), t * V);
}
fs.writeFileSync(outPath, Buffer.from(slice.buffer, slice.byteOffset, slice.byteLength));
fs.writeFileSync(outPath + '.json', JSON.stringify({ dir, positions, vocab: V, promptLen, seqLen: seq.length }));
console.log(`wrote ${outPath} (${positions} positions x ${V} vocab, ${(slice.byteLength / 2 ** 20).toFixed(1)} MB)`);
