// Correctness and timing for matmul_nbits_wasm_simd.h on Qwen2.5 1.5B shapes, single thread.
// Build first (docs/CUSTOM_BUILD.md step 2), then: node custom/kernel_test.mjs
//
// The reference below is written straight from the com.microsoft.MatMulNBits spec (B is
// (N, k_blocks, blob_size) bit-packed along K, low nibble first; zero_points packed the same way;
// dequantized = (q - zp) * scale). It deliberately does NOT reuse the kernel's deinterleave trick, so a
// shared misunderstanding of the layout cannot make both sides agree on the wrong answer.
import createModule from './build/kernel_test.mjs';

const Mod = await createModule();
let seed = 1;
const rnd = () => ((seed = (Math.imul(seed, 1103515245) + 12345) >>> 0) / 2 ** 32);

// Reference dequantized weight for column n, input k -- spec layout, computed independently of the kernel.
function refWeight(B, ZP, n, k, bits, blockSize, kBlocks, zpStride) {
  const blob = (blockSize * bits) / 8;
  const b = Math.floor(k / blockSize);
  const j = k % blockSize;
  const base = n * kBlocks * blob + b * blob;
  const q = bits === 4 ? (B[base + (j >> 1)] >> ((j & 1) * 4)) & 0x0f : B[base + j];
  let zp;
  if (ZP === null) zp = bits === 4 ? 8 : 128;
  else if (bits === 4) { const byte = ZP[n * zpStride + (b >> 1)]; zp = (b & 1) ? byte >> 4 : byte & 0x0f; }
  else zp = ZP[n * zpStride + b];
  return { q, zp, b };
}

const cases = [
  // [bits, N, K, M, blockSize, useZeroPoints, useBias, label, ORT fallback ms, budgetMs]
  [4, 128, 256, 3, 32, false, false, 'tiny 4-bit, exhaustive', null, null],
  [4, 128, 256, 3, 32, true, true, 'tiny 4-bit + zp + bias, exhaustive', null, null],
  [8, 128, 256, 3, 32, true, true, 'tiny 8-bit + zp + bias, exhaustive', null, null],
  [4, 128, 512, 2, 64, true, false, 'tiny 4-bit block 64', null, null],
  [4, 128, 512, 2, 128, true, false, 'tiny 4-bit block 128', null, null],
  [8, 128, 256, 2, 16, true, false, 'tiny 8-bit block 16', null, null],
  [4, 1536, 8960, 1, 32, true, false, 'down_proj', 52, 10],
  [4, 8960, 1536, 1, 32, true, false, 'gate_proj / up_proj', 50, 12],
  [4, 1536, 1536, 1, 32, true, false, 'q_proj / o_proj', null, 4],
  [8, 151936, 1536, 1, 32, false, false, 'lm_head (8-bit, no zp)', 980, 220],
  [4, 1536, 8960, 40, 32, true, false, 'down_proj, prefill M=40', null, 70],
  [4, 1536, 8960, 6, 32, true, false, 'down_proj, M=6 (partial tile: tm=2 at m0=4)', null, 16],
];

// Timing budgets are calibrated on an 8-core M1 Pro. A 2-core CI runner misses them with a perfectly
// good kernel, so speed is reported everywhere but only *enforced* when explicitly asked for.
const SPEED_GATE = process.env.KERNEL_SPEED_GATE === '1';
let failed = false;
for (const [bits, N, K, M, BS, useZP, useBias, label, ortMs, budgetMs] of cases) {
  if (!Mod._supported(bits, K, BS)) {
    console.log(`${label.padEnd(34)} FAIL Supported() is false for bits=${bits} block=${BS}`);
    failed = true;
    continue;
  }
  const kb = K / BS;
  const blob = (BS * bits) / 8;
  // Spec: zero_points is (N, ceil(k_blocks * bits / 8)); the 4-bit path deinterleaves A into M*K scratch.
  const zpStride = Math.ceil((kb * bits) / 8);
  const scratchSpec = bits === 4 ? M * K : 0;
  if (Mod._zp_stride(bits, K, BS) !== zpStride) {
    console.log(`${label.padEnd(34)} FAIL ZeroPointStride ${Mod._zp_stride(bits, K, BS)} != spec ${zpStride}`);
    failed = true;
    continue;
  }
  if (Mod._scratch_floats(bits, M, K) !== scratchSpec) {
    console.log(`${label.padEnd(34)} FAIL ScratchFloats ${Mod._scratch_floats(bits, M, K)} != spec ${scratchSpec}`);
    failed = true;
    continue;
  }

  const B = new Uint8Array(N * kb * blob);
  for (let i = 0; i < B.length; i++) B[i] = (rnd() * 256) | 0;
  const S = new Float32Array(N * kb);
  for (let i = 0; i < S.length; i++) S[i] = 0.001 + rnd() * 0.02;
  const A = new Float32Array(M * K);
  for (let i = 0; i < A.length; i++) A[i] = rnd() * 2 - 1;
  const ZP = useZP ? new Uint8Array(N * zpStride) : null;
  if (ZP) for (let i = 0; i < ZP.length; i++) ZP[i] = (rnd() * 256) | 0;
  const BIAS = useBias ? new Float32Array(N) : null;
  if (BIAS) for (let i = 0; i < BIAS.length; i++) BIAS[i] = rnd() * 2 - 1;

  const scratchFloats = Math.max(1, scratchSpec);
  const pA = Mod._malloc(A.byteLength);
  const pB = Mod._malloc(B.byteLength);
  const pS = Mod._malloc(S.byteLength);
  const pZ = ZP ? Mod._malloc(ZP.byteLength) : 0;
  const pBias = BIAS ? Mod._malloc(BIAS.byteLength) : 0;
  const pC = Mod._malloc(M * N * 4);
  const pX = Mod._malloc(scratchFloats * 4);
  // Re-read the heap views AFTER every allocation: growth can detach the old backing buffer.
  Mod.HEAPF32.set(A, pA >> 2);
  Mod.HEAPU8.set(B, pB);
  Mod.HEAPF32.set(S, pS >> 2);
  if (ZP) Mod.HEAPU8.set(ZP, pZ);
  if (BIAS) Mod.HEAPF32.set(BIAS, pBias >> 2);

  const run = () => Mod._run(bits, pA, M, K, N, pB, pS, pZ, BS, pBias, pC, pX);
  run();
  run();
  const reps = N > 100000 ? 3 : M * N * K > 5e7 ? 5 : 20;
  const t0 = performance.now();
  for (let r = 0; r < reps; r++) run();
  const ms = (performance.now() - t0) / reps;

  const C = Mod.HEAPF32.subarray(pC >> 2, (pC >> 2) + M * N);

  // Exhaustive for the small shapes, a large random sample for the production ones.
  const exhaustive = M * N * K <= 6e8;   // covers every case in the table
  const pairs = [];
  if (exhaustive) {
    for (let m = 0; m < M; m++) for (let n = 0; n < N; n++) pairs.push([m, n]);
  } else {
    for (let s = 0; s < 400; s++) pairs.push([(rnd() * M) | 0, (rnd() * N) | 0]);
    // Always include the edges, where off-by-one block/lane bugs hide.
    for (const n of [0, 1, N - 2, N - 1]) pairs.push([0, n], [M - 1, n]);
  }

  let maxErr = 0;
  let maxRef = 0;
  let worst = null;
  for (const [m, n] of pairs) {
    let ref = 0;
    for (let k = 0; k < K; k++) {
      const { q, zp, b } = refWeight(B, ZP, n, k, bits, BS, kb, zpStride);
      ref += A[m * K + k] * (q - zp) * S[n * kb + b];
    }
    if (BIAS) ref += BIAS[n];
    const err = Math.abs(C[m * N + n] - ref);
    if (err > maxErr) { maxErr = err; worst = [m, n, C[m * N + n], ref]; }
    maxRef = Math.max(maxRef, Math.abs(ref));
  }

  const rel = maxRef > 0 ? maxErr / maxRef : maxErr;
  const okMath = rel < 1e-4;
  const okSpeed = budgetMs === null || ms <= budgetMs;
  const ok = okMath && (okSpeed || !SPEED_GATE);
  failed ||= !ok;

  const checked = exhaustive ? `all ${pairs.length}` : `${pairs.length} sampled`;
  let line = `${label.padEnd(34)} M=${String(M).padEnd(3)} ${ms.toFixed(2).padStart(8)} ms`;
  if (ortMs) line += `  (ORT fallback ${ortMs} ms, ${(ortMs / ms).toFixed(1)}x)`;
  if (budgetMs !== null) {
    line += `  [budget ${budgetMs} ms${okSpeed ? '' : SPEED_GATE ? ' EXCEEDED' : ' over, not gated'}]`;
  }
  line += `  rel err ${rel.toExponential(1)} over ${checked}  ${ok ? 'ok' : 'FAIL'}`;
  console.log(line);
  if (!okMath && worst) {
    const [m, n, got, want] = worst;
    console.log(`    worst at m=${m} n=${n}: got ${got}, want ${want}`);
  }

  for (const p of [pA, pB, pS, pZ, pBias, pC, pX]) if (p) Mod._free(p);
}

console.log(failed ? '\nFAILED' : '\nall cases pass'
  + (SPEED_GATE ? ' (speed gated)' : ' (correctness gated; set KERNEL_SPEED_GATE=1 to enforce timings)'));
process.exit(failed ? 1 : 0);
