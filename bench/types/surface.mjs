// Do src/engine.d.mts and src/engine.mjs still describe the same thing?
//
//   node bench/types/surface.mjs [modelDir]
//
// tsc proves the declarations are internally consistent and that they reject misuse (bad.mts), but not
// that they match the module: a member renamed in engine.mjs and left in the .d.mts type-checks fine and
// is wrong. So compare both directions against the live objects. The engine's own members need a real
// session, which is why this takes a model -- the smallest converted one is enough, since the surface
// does not depend on which.
import fs from 'fs';

const dir = process.argv[2] || 'model-gemma-3-270m';
const d = fs.readFileSync('src/engine.d.mts', 'utf8');
const mod = await import('../../src/engine.mjs');

let bad = 0;
const compare = (what, real, declared) => {
  const missing = [...real].filter(n => !declared.has(n)).sort();
  const extra = [...declared].filter(n => !real.has(n)).sort();
  console.log(`${what}: ${real.size} at runtime, ${declared.size} declared`);
  if (missing.length) { console.log(`  undeclared:        ${missing.join(' ')}`); bad++; }
  if (extra.length)   { console.log(`  declared, absent:  ${extra.join(' ')}`); bad++; }
  if (!missing.length && !extra.length) console.log('  exact match');
};

// Module exports. Values only: types have no runtime counterpart to compare against.
compare('module exports',
  new Set(Object.keys(mod)),
  new Set([...d.matchAll(/^export (?:declare )?(?:const|function|class) (\w+)/gm)].map(m => m[1])));

// Engine members, from an engine that actually exists.
const { Tokenizer } = await import('@huggingface/tokenizers');
const ort = await import('onnxruntime-web');
ort.env.wasm.numThreads = Number(process.env.THREADS || 2);
ort.env.logLevel = 'error';
const tok = new Tokenizer(JSON.parse(fs.readFileSync(`${dir}/tokenizer.json`)),
                          JSON.parse(fs.readFileSync(`${dir}/tokenizer_config.json`)));
const model = new Uint8Array(fs.readFileSync(`${dir}/model.onnx`));
const data = fs.existsSync(`${dir}/model.json`)
  ? JSON.parse(fs.readFileSync(`${dir}/model.json`)).externalData
      .map(path => ({ path, data: new Uint8Array(fs.readFileSync(`${dir}/${path}`)) }))
  : new Uint8Array(fs.readFileSync(`${dir}/model.onnx_data`));
const config = JSON.parse(fs.readFileSync(`${dir}/config.json`));
const eng = await mod.createEngine(ort, tok, { model, data, ep: 'wasm', config });

// `for...in` reaches the getters, which are on the object rather than in Object.keys.
const live = new Set(); for (const k in eng) live.add(k);
const body = d.slice(d.indexOf('export interface Engine {'), d.indexOf('/** Build a decode engine'));
compare('Engine members', live,
  new Set([...body.matchAll(/^ {2}(?:readonly )?(\w+)[(?:]/gm)].map(m => m[1])));

await eng.dispose();
console.log(bad ? '\nFAIL: engine.d.mts and engine.mjs disagree' : '\nok: declarations match the module');
process.exit(bad ? 1 : 0);
