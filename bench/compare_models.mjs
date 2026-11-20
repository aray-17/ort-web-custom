// Compare two converted models on the same held-out text, in the runtime that will actually serve them.
//
// Cross-entropy per token (and its exponential, perplexity) is the right metric here because it is
// comparable across models in a way that greedy-token matching is not: the two models have different
// weights, so there is no shared reference continuation to match against, but both can be scored on how
// well they predict the *same* fixed text. Lower is better.
//
// Teacher-forced in one pass, so this measures the model, not the sampling loop.
//
// Usage: THREADS=6 node bench/compare_models.mjs model:28 model-3b:36
import fs from 'fs';

const ort = await import('onnxruntime-web');
ort.env.wasm.numThreads = Number(process.env.THREADS || 6);
ort.env.logLevel = 'error';

// Held-out passages, deliberately mixed: prose, code, and instruction-following, so one domain does not
// decide the result. A code model and a general model should trade places across these.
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

function logSoftmaxAt(data, off, V) {
  let max = -Infinity;
  for (let i = 0; i < V; i++) if (data[off + i] > max) max = data[off + i];
  let sum = 0;
  for (let i = 0; i < V; i++) sum += Math.exp(data[off + i] - max);
  return { max, logSum: Math.log(sum) + max };
}

async function score(dir, layers) {
  const { Tokenizer } = await import('@huggingface/tokenizers');
  const tok = new Tokenizer(
    JSON.parse(fs.readFileSync(`${dir}/tokenizer.json`)),
    JSON.parse(fs.readFileSync(`${dir}/tokenizer_config.json`)),
  );

  // Sharded weights list their files in model.json; otherwise there is one model.onnx_data.
  let externalData;
  if (fs.existsSync(`${dir}/model.json`)) {
    externalData = JSON.parse(fs.readFileSync(`${dir}/model.json`)).externalData
      .map(path => ({ path, data: `${dir}/${path}` }));
  } else {
    const p = `${dir}/model.onnx_data`;
    const sz = fs.statSync(p).size;
    externalData = [{ path: 'model.onnx_data', data: sz < 2 ** 31 ? new Uint8Array(fs.readFileSync(p)) : p }];
  }

  const sess = await ort.InferenceSession.create(
    new Uint8Array(fs.readFileSync(`${dir}/model.onnx`)), { executionProviders: ['wasm'], externalData });
  const wantsPos = sess.inputNames.includes('position_ids');

  const out = {};
  for (const [name, text] of Object.entries(PASSAGES)) {
    const ids = Array.from(tok.encode(text).ids ?? tok.encode(text));
    const feed = {
      input_ids: new ort.Tensor('int64', BigInt64Array.from(ids.map(BigInt)), [1, ids.length]),
      attention_mask: new ort.Tensor('int64', new BigInt64Array(ids.length).fill(1n), [1, ids.length]),
    };
    if (wantsPos) {
      feed.position_ids = new ort.Tensor(
        'int64', BigInt64Array.from(ids.map((_, i) => BigInt(i))), [1, ids.length]);
    }
    for (let i = 0; i < layers; i++) {
      feed[`past_key_values.${i}.key`] = new ort.Tensor('float32', new Float32Array(0), [1, 2, 0, 128]);
      feed[`past_key_values.${i}.value`] = new ort.Tensor('float32', new Float32Array(0), [1, 2, 0, 128]);
    }
    const r = await sess.run(feed);
    const V = r.logits.dims[2], data = r.logits.data;

    // Position t predicts token t+1, so score t = 0 .. n-2.
    let nll = 0, correct = 0;
    for (let t = 0; t + 1 < ids.length; t++) {
      const off = t * V, next = ids[t + 1];
      const { logSum } = logSoftmaxAt(data, off, V);
      nll += logSum - data[off + next];
      let arg = 0;
      for (let i = 1; i < V; i++) if (data[off + i] > data[off + arg]) arg = i;
      if (arg === next) correct++;
    }
    const n = ids.length - 1;
    out[name] = { tokens: ids.length, ce: nll / n, ppl: Math.exp(nll / n), top1: correct / n };
  }
  await sess.release?.();
  return out;
}

const specs = (process.argv.slice(2).length ? process.argv.slice(2) : ['model:28', 'model-3b:36'])
  .map(s => { const [dir, layers] = s.split(':'); return { dir, layers: Number(layers) }; });

const results = [];
for (const { dir, layers } of specs) {
  process.stdout.write(`scoring ${dir} (${layers} layers) ... `);
  const t0 = Date.now();
  results.push({ dir, scores: await score(dir, layers) });
  console.log(`${((Date.now() - t0) / 1000).toFixed(1)}s`);
}

const names = Object.keys(PASSAGES);
console.log('\ncross-entropy per token (lower is better), and next-token top-1 accuracy\n');
console.log(`${'passage'.padEnd(12)}` + results.map(r => r.dir.padStart(22)).join(''));
for (const p of names) {
  const row = results.map(r => {
    const s = r.scores[p];
    return `${s.ce.toFixed(3)} (ppl ${s.ppl.toFixed(1)}, ${(s.top1 * 100).toFixed(0)}%)`.padStart(22);
  }).join('');
  console.log(`${p.padEnd(12)}${row}`);
}
const mean = r => names.reduce((a, p) => a + r.scores[p].ce, 0) / names.length;
console.log(`${'mean CE'.padEnd(12)}` + results.map(r => mean(r).toFixed(3).padStart(22)).join(''));

if (results.length === 2) {
  const [a, b] = results;
  const d = mean(a) - mean(b);
  console.log(`\n${b.dir} is ${d > 0 ? 'better' : 'worse'} by ${Math.abs(d).toFixed(3)} nats/token ` +
    `(${((Math.exp(Math.abs(d)) - 1) * 100).toFixed(0)}% ${d > 0 ? 'lower' : 'higher'} perplexity).`);
  console.log('Same tokenizer family and same passages, so these are directly comparable.');
}
