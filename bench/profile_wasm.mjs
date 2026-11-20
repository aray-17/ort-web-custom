// Per-op time for one decode step on the WASM CPU EP (ORT profiling). Shows the MatMulNBits fallback.
// Usage: node bench/profile_wasm.mjs <modelDir>
// ORT's WASM module writes the profile straight to fd 1, so the session runs in a child process.
import fs from 'fs';
import { execFileSync } from 'child_process';
const dir = process.argv[2] || 'model';
if (!process.env.PROFILE_CHILD) {
  const out = execFileSync(process.execPath, [process.argv[1], dir], { env: { ...process.env, PROFILE_CHILD: '1' }, maxBuffer: 1 << 28 }).toString();
  const ms = out.match(/STEP_MS (\d+)/)[1];
  const ev = JSON.parse(out.slice(out.indexOf('['), out.lastIndexOf(']') + 1)).filter(e => e.cat === 'Node' && e.name.endsWith('_kernel_time'));
  const last = ev.slice(ev.length / 2), agg = {};
  for (const e of last) agg[e.args.op_name] = (agg[e.args.op_name] || 0) + e.dur;
  const tot = Object.values(agg).reduce((a, b) => a + b, 0);
  console.log(`one decode step: ${ms} ms`);
  for (const [k, v] of Object.entries(agg).sort((a, b) => b[1] - a[1]).slice(0, 6))
    console.log(`  ${k.padEnd(30)} ${(v / 1000).toFixed(1).padStart(8)} ms  ${(100 * v / tot).toFixed(1)}%`);
  const lm = last.find(e => e.name.startsWith('/lm_head'));
  if (lm) console.log(`  lm_head alone: ${(lm.dur / 1000).toFixed(0)} ms`);
} else {
  const ort = await import('onnxruntime-web');
  ort.env.wasm.numThreads = 1;
  const s = await ort.InferenceSession.create(new Uint8Array(fs.readFileSync(`${dir}/model.onnx`)), { executionProviders: ['wasm'], enableProfiling: true,
    externalData: fs.existsSync(`${dir}/model.json`)
      ? JSON.parse(fs.readFileSync(`${dir}/model.json`)).externalData.map(path => ({ path, data: `${dir}/${path}` }))
      : [{ path: 'model.onnx_data', data: new Uint8Array(fs.readFileSync(`${dir}/model.onnx_data`)) }] });
  const E = () => new ort.Tensor('float32', new Float32Array(0), [1, 2, 0, 128]);
  const i64 = v => new ort.Tensor('int64', BigInt64Array.from([v]), [1, 1]);
  const feed = { input_ids: i64(785n), attention_mask: i64(1n), position_ids: i64(0n) };
  // Layer count and whether position_ids exists both follow the model: 28 and required for Qwen2.5 1.5B,
  // 36 and absent for the genai-shaped Coder 3B.
  const L = s.inputNames.filter(n => /^past_key_values\.\d+\.key$/.test(n)).length;
  for (let i = 0; i < L; i++) { feed[`past_key_values.${i}.key`] = E(); feed[`past_key_values.${i}.value`] = E(); }
  if (!s.inputNames.includes('position_ids')) delete feed.position_ids;
  await s.run(feed);
  const t = performance.now(); await s.run(feed);
  console.log(`STEP_MS ${Math.round(performance.now() - t)}`);
  s.endProfiling();
}
