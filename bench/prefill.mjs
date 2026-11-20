// Prefill throughput: how fast can this path *read* text, as opposed to generate it?
//
// Every other benchmark here measures decode (one token at a time, memory-bandwidth bound). Bulk
// workloads -- summarising a document, building a table of contents, enriching a file -- are the opposite
// shape: a large prompt in, a short answer out. Their cost is almost entirely prefill, and prefill is a
// GEMM over M rows rather than a GEMV, so it amortises weight reads across M and behaves nothing like the
// decode numbers.
//
// Reports tokens/second of prompt ingestion at several prompt lengths, which is the number to multiply a
// corpus size by when sizing this kind of job.
//
// Usage: THREADS=6 node bench/prefill.mjs model:28 [model-3b:36]
import fs from 'fs';

const ort = await import('onnxruntime-web');
ort.env.wasm.numThreads = Number(process.env.THREADS || 6);
ort.env.logLevel = 'error';

const LENGTHS = (process.env.LENGTHS || '128,512,1024,2048').split(',').map(Number);

function externalData(dir) {
  if (fs.existsSync(`${dir}/model.json`)) {
    return JSON.parse(fs.readFileSync(`${dir}/model.json`)).externalData
      .map(path => ({ path, data: `${dir}/${path}` }));
  }
  const p = `${dir}/model.onnx_data`;
  const sz = fs.statSync(p).size;
  return [{ path: 'model.onnx_data', data: sz < 2 ** 31 ? new Uint8Array(fs.readFileSync(p)) : p }];
}

async function measure(dir, layers) {
  const sess = await ort.InferenceSession.create(
    new Uint8Array(fs.readFileSync(`${dir}/model.onnx`)),
    { executionProviders: ['wasm'], externalData: externalData(dir) });
  const wantsPos = sess.inputNames.includes('position_ids');

  const rows = [];
  for (const n of LENGTHS) {
    // Arbitrary in-vocabulary ids: prefill cost depends on shape, not on which tokens they are.
    const ids = Array.from({ length: n }, (_, i) => 1000 + (i % 20000));
    const feed = {
      input_ids: new ort.Tensor('int64', BigInt64Array.from(ids.map(BigInt)), [1, n]),
      attention_mask: new ort.Tensor('int64', new BigInt64Array(n).fill(1n), [1, n]),
    };
    if (wantsPos) {
      feed.position_ids = new ort.Tensor('int64', BigInt64Array.from(ids.map((_, i) => BigInt(i))), [1, n]);
    }
    for (let i = 0; i < layers; i++) {
      feed[`past_key_values.${i}.key`] = new ort.Tensor('float32', new Float32Array(0), [1, 2, 0, 128]);
      feed[`past_key_values.${i}.value`] = new ort.Tensor('float32', new Float32Array(0), [1, 2, 0, 128]);
    }

    await sess.run(feed);                       // warm
    const t0 = performance.now();
    const out = await sess.run(feed);
    const ms = performance.now() - t0;
    for (const v of Object.values(out)) v.dispose?.();
    rows.push({ n, ms, tps: n / (ms / 1000) });
  }
  await sess.release?.();
  return rows;
}

const specs = (process.argv.slice(2).length ? process.argv.slice(2) : ['model:28'])
  .map(s => { const [dir, layers] = s.split(':'); return { dir, layers: Number(layers) }; });

console.log(`prefill throughput, WASM CPU, ${ort.env.wasm.numThreads} threads\n`);
for (const { dir, layers } of specs) {
  const rows = await measure(dir, layers);
  console.log(`${dir} (${layers} layers)`);
  for (const r of rows) {
    console.log(`   ${String(r.n).padStart(5)} tokens  ${r.ms.toFixed(0).padStart(7)} ms   ` +
      `${r.tps.toFixed(0).padStart(5)} tok/s prefill`);
  }
  const best = rows.reduce((a, b) => (b.tps > a.tps ? b : a));
  // What that rate means for bulk work. ~4 chars/token is typical for English prose.
  const perMB = (1e6 / 4) / best.tps;
  console.log(`   best ${best.tps.toFixed(0)} tok/s -> ~${(perMB / 60).toFixed(1)} min per MB of text ` +
    `(~250k tokens/MB)\n`);
}
