// Does the installed ort-wasm artifact route MatMulNBits through the custom kernel, and is it correct?
//
// Loads the tiny model from bench/make_tiny_nbits.py through the WASM CPU EP, watches for the kernel's
// one-shot activation log, and compares the output against the numpy reference. This is the cheap gate
// that catches the failure the review called most likely: swapping in an artifact that is never loaded,
// or loading one whose kernel never fires, while everything still reports success.
//
// ORT's WASM module writes its log straight to the process file descriptors, bypassing Node's `console`
// and `process.stdout`, so hooking console here would see nothing. The session therefore runs in a child
// process whose combined output we capture -- the same reason bench/profile_wasm.mjs forks.
//
// Usage: [WASM_DIR=vendor/ort-custom] node bench/kernel_active.mjs [tiny_nbits.onnx] [--expect-active|--expect-stock]
//
// Without WASM_DIR this checks whatever is installed in node_modules, which is stock until custom/install.sh
// has run. With it, it checks that directory's artifact and installs nothing.
import fs from 'fs';
import { spawnSync } from 'child_process';

const MARK = 'ort-web-custom: WASM SIMD MatMulNBits kernel active';
const args = process.argv.slice(2);
// Default to where bench/make_tiny_nbits.py writes it (next to this script), whatever the cwd.
const modelPath = args.find(a => !a.startsWith('--')) || new URL('tiny_nbits.onnx', import.meta.url).pathname;

if (!process.env.KERNEL_ACTIVE_CHILD) {
  const expectActive = args.includes('--expect-active');
  const expectStock = args.includes('--expect-stock');

  const r = spawnSync(process.execPath, [process.argv[1], modelPath], {
    env: { ...process.env, KERNEL_ACTIVE_CHILD: '1' },
    encoding: 'utf8',
    maxBuffer: 1 << 26,
  });
  const output = (r.stdout || '') + (r.stderr || '');
  const active = output.includes(MARK);

  const m = output.match(/RESULT (\{.*\})/);
  if (!m) {
    console.error(output.slice(-2000));
    console.error('FAIL: child produced no result');
    process.exit(1);
  }
  const res = JSON.parse(m[1]);

  console.log(`model      ${modelPath} (${res.bits}-bit, K=${res.K} N=${res.N} ` +
    `block=${res.block_size}, zero_points=${res.zero_points})`);
  console.log(`output     ${res.count} values, rel err ${res.rel.toExponential(2)} ${res.okMath ? 'ok' : 'FAIL'}`);
  console.log(`kernel     ${active ? 'ACTIVE (custom artifact)' : 'not active (stock artifact)'}`);

  let bad = !res.okMath;
  if (expectActive && !active) { console.log('FAIL: expected the custom kernel to be active'); bad = true; }
  if (expectStock && active) { console.log('FAIL: expected a stock artifact'); bad = true; }
  process.exit(bad ? 1 : 0);
}

// ---- child: run the session and print one RESULT line ----
const ort = await import('onnxruntime-web');
ort.env.wasm.numThreads = 1;
if (process.env.WASM_DIR) {
  const at = f => new URL(`${process.env.WASM_DIR.replace(/\/$/, '')}/${f}`, `file://${process.cwd()}/`).href;
  ort.env.wasm.wasmPaths = { mjs: at('ort-wasm-simd-threaded.mjs'), wasm: at('ort-wasm-simd-threaded.wasm') };
}
ort.env.logLevel = 'warning';   // the kernel announces itself at WARNING

const meta = JSON.parse(fs.readFileSync(modelPath.replace('.onnx', '.json'), 'utf8'));
const sess = await ort.InferenceSession.create(new Uint8Array(fs.readFileSync(modelPath)),
  { executionProviders: ['wasm'] });
const A = new ort.Tensor('float32', Float32Array.from(meta.input), [meta.M, meta.K]);
const out = await sess.run({ A });

const got = out.Y.data, want = meta.expected;
let maxErr = 0, maxRef = 0;
for (let i = 0; i < want.length; i++) {
  maxErr = Math.max(maxErr, Math.abs(got[i] - want[i]));
  maxRef = Math.max(maxRef, Math.abs(want[i]));
}
const rel = maxRef > 0 ? maxErr / maxRef : maxErr;
console.log(`RESULT ${JSON.stringify({
  bits: meta.bits, K: meta.K, N: meta.N, block_size: meta.block_size,
  zero_points: meta.zero_points, count: want.length, rel, okMath: rel < 1e-4,
})}`);
