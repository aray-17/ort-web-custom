# Using this in your own web app

What to host, how to load it, and the limits. Measurements are from [FINDINGS.md](FINDINGS.md), taken on an Apple
M1 Pro (8 cores, 16 GB, Apple `metal-3` GPU).

## Quickstart

```sh
tools/package.sh                    # -> dist/ort-web-custom/ (15 MB); pass a directory to change it
```

Copy that directory into your app. Nothing else from this repo is needed at runtime:

```
dist/ort-web-custom/
  runtime/ort-wasm-simd-threaded.{mjs,wasm}   the replacement CPU runtime
  engine.mjs, engine.d.mts                    decode loop, KV cache across turns, KV trimming, and its types
  tools/                                      the converter, and a check that the kernel is running
  patch/                                      what you need to rebuild the runtime or move it to a newer ORT
  manifest.json                               versions, what it replaces, which bundles load it
  README.md                                   usage, with the file hashes
```

From inside it, produce a model:

```sh
pip install onnx numpy
python3 tools/convert.py --model qwen3.5-0.8b   # downloads and converts; shards anything over 1.9 GB
python3 tools/convert.py --list                 # every preset: Qwen, Llama 3.2, Gemma 3, LFM3, Aion
```

Then serve everything with the [headers below](#serving-requirements) and load it as in [Wiring it up](#wiring-it-up).

## Before you ship

1. **Match the bundle to the execution provider.** `ep: 'wasm'` under the JSPI bundle runs the stock kernels at
   0.2 tok/s and reports no error. See [Bundles](#bundles). To check in your build:
   `python3 tools/make_tiny_nbits.py && WASM_DIR=runtime node tools/kernel_active.mjs --expect-active`.
2. **Call `dispose()` when you finish with a model.** Each session owns its weights (1.15 GB for the 1.5B, 2.2 GB for
   the 3B) inside a 4 GiB address space. Three live 1.5B sessions throw `std::bad_alloc`. When switching models,
   dispose of the old engine before creating the new one.
3. **Send the COOP/COEP headers.** Without them the runtime falls back to one thread, about 4x slower, with only a
   console warning.
4. **Test on mobile.** This has not been tried. These models need a 1.15 to 2.2 GB heap, and mobile browsers often
   allow much less than desktop ones.

## What to host

| File | Where it comes from | Size |
|---|---|---|
| `ort-wasm-simd-threaded.{mjs,wasm}` | `tools/package.sh`, or `vendor/ort-custom/` | 15 MB |
| `model.onnx` | `tools/convert.py` | 1.1 MB (0.25 MB for the 3B) |
| `model.onnx_data`, or `model.onnx_data.N` | `tools/convert.py`, `tools/shard_external.py` | 1.07 GiB (2.14 GB for the 3B) |
| `model.json` | written by both of the above | a few hundred bytes |
| `tokenizer.json`, `tokenizer_config.json` | fetched by `tools/convert.py` | 7 MB |

`model.json` lists the weight files:

```json
{ "externalData": ["model.onnx_data.0", "model.onnx_data.1", "model.onnx_data.2"], "total": 2296365056 }
```

Read it, fetch what it names, and pass `createEngine` an array of `{path, data}`. The same code then handles a
single-file model and a sharded one. Keep the files together, because `model.onnx` refers to its weights by relative
path.

### Converting a model

`tools/convert.py` downloads the upstream export and rewrites it. Models are not included here; you host your own copy
under the model's licence. Converting the 1.5B needs about 2.5 GB of RAM and 3 GB of free disk.

To convert an export that has no preset:

```sh
# an fp32 embedding tied to the lm_head
python3 tools/convert.py --hf-repo <repo> --src model_q4.onnx --out model-x
# the lm_head is already quantized
python3 tools/convert.py --embed-only --hf-repo <repo> --src model_q4.onnx --out model-x
```

`--hf-repo` is where the tokenizer and config come from.

The first form needs a `Transpose(model.embed_tokens.weight)` in the graph. If there is none, it stops and suggests
`--embed-only`.

To check a converted Qwen2.5 1.5B:

```sh
pip install onnxruntime 'tokenizers<1'
python3 tools/verify.py                  # expect 32/32 greedy, top-1 1.000, mean KL 0.0002
```

### Large weight files

Chromium fails a single `fetch` of about 2 GB, so split larger weights. The presets in `tools/convert.py` do this
above 1.9 GB; for anything else:

```sh
python3 tools/shard_external.py model-3b            # -> model.onnx_data.{0,1,2} + model.json
```

Fetch the shards with `arrayBuffer()`. Blobs count against a storage quota, and the 3B's third shard failed as a Blob
after the first two had loaded.

Node's `readFileSync` stops at 2 GiB. onnxruntime-web accepts a path for external data and streams it:

```js
const size = fs.statSync(dataPath).size;
const data = size < 2 ** 31 ? new Uint8Array(fs.readFileSync(dataPath)) : dataPath;
```

## Serving requirements

WASM threads need `SharedArrayBuffer`, which needs cross-origin isolation. Send these on every response, as `serve.py`
does:

```
Cross-Origin-Opener-Policy: same-origin
Cross-Origin-Embedder-Policy: require-corp
```

Serve `.wasm` as `application/wasm` and `.mjs` as `text/javascript`.

## Wiring it up

Run ORT in a Worker so it does not block the page. `workbench/worker.mjs` is a working example. The main parts:

```js
// 1. The bundle must match the execution provider.
const ort = await import('onnxruntime-web/dist/ort.wasm.min.mjs');   // CPU
// const ort = await import('onnxruntime-web/dist/ort.jspi.min.mjs'); // WebGPU

// 2. Point at the custom runtime.
ort.env.wasm.wasmPaths = {
  mjs:  new URL('./runtime/ort-wasm-simd-threaded.mjs',  import.meta.url).href,
  wasm: new URL('./runtime/ort-wasm-simd-threaded.wasm', import.meta.url).href,
};

// 3. Leave two cores free. On an M1 Pro, 6 threads gave 20.8 tok/s and 8 gave 18.6.
ort.env.wasm.numThreads = Math.max(1, Math.min(navigator.hardwareConcurrency - 2, 8));

// 4. Fetch the files that model.json names.
const get = async f => new Uint8Array(await (await fetch(`model/${f}`)).arrayBuffer());
const config = await (await fetch('model/config.json')).json();
const { externalData } = await (await fetch('model/model.json')).json();
const data = await Promise.all(externalData.map(async path => ({ path, data: await get(path) })));

const engine = await createEngine(ort, tokenizer, { model: await get('model.onnx'), data, ep: 'wasm', config });
```

`src/engine.mjs` runs unchanged in Node, a page or a Worker. `tokenizer` is a `Tokenizer` from
`@huggingface/tokenizers`.

Inside this repository you can instead run `custom/install.sh vendor/ort-custom`, which swaps the runtime into
`node_modules` and keeps `.npm` backups. `custom/install.sh restore` undoes it.

### createEngine options

```js
createEngine(ort, tokenizer, {
  model,                  // Uint8Array of model.onnx
  data,                   // Uint8Array, a Blob, a path string (Node), or an array of { path, data }
  ep,                     // 'wasm' | 'webgpu'

  config,                 // the model's config.json, parsed: layer count, layer types, RoPE layout
  numLayers,              // used only if you pass no config
  thinking: false,        // Qwen3 / Qwen3.5 / LFM3: open a <think> block before each answer
  system,                 // system prompt. Qwen2.5 has a default. Gemma has no system role, so its template
                          // puts this in the first user turn
  date,                   // the date Llama 3.2's and Aion's templates print (Date or 'YYYY-MM-DD'); today
  sampling: GREEDY,       // { temperature, topK, topP, presencePenalty, seed }; temperature 0 = greedy
  kvOnGpu: false,         // WebGPU only: keep the KV cache in device memory
  kvDtype: 'auto',        // read off the session; or 'float32' / 'float16'
  maxContext: 4096,       // step() throws past this
  keepLogits: false,      // copy full logits out of each step, for comparing with a reference

  autoTrim: false,        // trim the KV cache instead of throwing at maxContext
  sinkTokens: 32,         // entries kept from the front when trimming
  recentTokens: 3072,     // entries kept from the back
  trimAt: 3686,           // cache length that triggers an automatic trim
  ropeTheta,              // fallback only; per-layer RoPE comes from config
})
```

Pass `config`. The engine needs the layer count before the session exists, because `preferredOutputLocation` is set at
creation. It warns if the model does not match.

It returns:

- methods `step`, `generate`, `chatTurn`, `reset`, `decode`, `splitReply`, `turnIds`, `closeIds`, `trimKV`, `dispose`
  and `cacheTensor`;
- read-only `ctx`, `cacheLen`, `kvMB`, `maxContext`, `kvDtype`, `layers`, `hybrid`, `canTrim`, `trimBlocked` (the
  reason, when it cannot trim), `family` and `recommendedSampling`;
- a settable `sampling`.

Notes:

- `chatTurn(text, maxNew, onToken, { sampling })` throws an error with `code: 'CONTEXT_FULL'` before starting a turn
  that could overrun `maxContext`.
- `splitReply(ids)` separates a thinking block from the answer, and works on a partial turn while streaming.
- `recommendedSampling` is the model card's setting for the model and mode. Use it for thinking modes: Qwen3's card
  warns that greedy decoding with thinking on can repeat endlessly.

## Bundles

Each onnxruntime-web bundle loads a differently named `.wasm`:

| Bundle | EP | File it loads | Download | Heap after load | Speed |
|---|---|---|---|---|---|
| **`ort.jspi.min.mjs`** | WebGPU | `ort-wasm-simd-threaded.jspi.wasm` | 16.0 MB | 23 MB | 26.6 tok/s |
| `ort.webgpu.min.mjs` | WebGPU | `ort-wasm-simd-threaded.asyncify.wasm` | 25.5 MB | 23 MB | 26.4 tok/s |
| **`ort.wasm.min.mjs`**, `ort.node.min.mjs` | WASM CPU | `ort-wasm-simd-threaded.wasm`, which this repo replaces | 15.1 MB (custom) | 1,154 MB | 20.8 tok/s |
| `ort.min.mjs` | JSEP | `ort-wasm-simd-threaded.jsep.wasm` | 27.0 MB | | fails to load the model |

Use `ort.jspi.min.mjs` with WebGPU, and fall back to `ort.wasm.min.mjs` with the custom runtime when there is no GPU
adapter. Choose both together:

```js
const adapter = navigator.gpu ? await navigator.gpu.requestAdapter() : null;
const [bundle, ep] = adapter
  ? ['ort.jspi.min.mjs', 'webgpu']
  : ['ort.wasm.min.mjs', 'wasm'];
```

The CPU EP also runs under the JSPI bundle, but with that bundle's own stock kernels. Nothing fails; decoding is just
0.2 tok/s. `workbench/worker.mjs` refuses the combination, and `bench/kernel_active.mjs --expect-active` checks that the
custom kernel ran:

```sh
python3 bench/make_tiny_nbits.py
WASM_DIR=vendor/ort-custom node bench/kernel_active.mjs --expect-active   # must print ACTIVE
```

A bare `import 'onnxruntime-web'` resolves to `ort.min.mjs`, the deprecated JSEP build. It rejects the 8-bit lm_head
with `Only 2b and 4b quantization is supported for MatMulNBits op`.

`ort.webgpu.min.mjs` matches JSPI on correctness, heap and speed, but its `.wasm` is 9.5 MB larger. It would only help
in a browser that has WebGPU but not JSPI, and none was available to test.

## Memory and limits

| | WebGPU (1.5B) | WASM CPU (1.5B) | WASM CPU (3B) |
|---|---|---|---|
| Speed, short context | 25.5 tok/s | 20.8 tok/s (6 threads) | 11.4 tok/s (6 threads) |
| Speed at longer context | 18.4 at ~750 | 12.6 at ~1,475 | 9.0 at ~770 |
| WASM heap after load | 23 MB | 1,154 MB | 2,207 MB |
| Heap over a long chat | flat (82 MB) | grows with context, then flat | grows to 2,401 MB, then flat |
| Where the weights live | GPU memory (~1.5 GB) | the WASM heap | the WASM heap |

- **The WASM address space is 4 GiB.** On the CPU path the weights must be in the heap, because the CPU kernels read
  them there. On WebGPU they are uploaded to the device and the staging copy is freed, whether you pass a Blob or a
  `Uint8Array`.
- **Context is capped at 4,096 tokens** by default (`DEFAULT_MAX_CONTEXT`). That costs 224 MB of KV cache for the 1.5B
  (56 KB per token) and 295 MB for the 3B (72 KB per token). Qwen2.5 allows 32,768 tokens, which does not fit. Past the
  cap the engine throws an error, or trims if `autoTrim` is on.
- **WebGPU needs about 1.5 GB of free GPU memory** for the 1.5B. On an integrated GPU that comes out of system RAM.
- **q4f16 exports do not work.** They give wrong output on WebGPU, as does the unmodified upstream export, and run
  slower than fp32 on the CPU (FINDINGS.md section 7).
- onnxruntime-web does not put the weights in Emscripten's in-memory filesystem (MEMFS). External data goes through
  `_malloc`, so there is no file to unlink after loading.

Which models fit on the CPU path:

| Model | Converted | Heap after load | Decode, 6 threads | Space left |
|---|---|---|---|---|
| Qwen2.5 1.5B Instruct | 1.07 GiB | 1,154 MB | 20.8 tok/s | ~2.6 GiB |
| Qwen2.5 Coder 3B Instruct | 2.14 GB | 2,207 MB | 11.4 tok/s | ~1.6 GiB |
| Llama 3.2 3B Instruct | 2.16 GiB | 2,384 MB (after a 4-turn check) | 6.4 tok/s at 450 tokens of context | ~1.6 GiB |
| A ~7B 4-bit export (estimate) | ~4 GB | | | does not fit |

Not tested:

| | |
|---|---|
| Mobile browsers | Never tried. |
| Models larger than 3B | Never tried. The 7B row above is arithmetic. |
| Non-Apple GPUs | Only an Apple `metal-3` adapter was used. |
| Context beyond ~1,475 tokens | The longest measured run. The 4,096 cap is a memory budget. |
| Conversations beyond 20 turns | The longest measured run. |

## Long conversations

When the context fills you can call `reset()`, or trim the KV cache. `trimKV({ sink, recent })` keeps `sink` entries
from the front and `recent` from the back, and drops the middle. `autoTrim` does it for you:

```js
const eng = await createEngine(ort, tok, {
  model, data, ep: 'wasm', config,
  autoTrim: true,         // trim instead of throwing at maxContext
  sinkTokens: 32,         // kept from the front
  recentTokens: 3072,     // kept from the back
  trimAt: 3686,           // trim when the cache reaches this
});
await eng.trimKV();       // or call it yourself
eng.cacheLen;             // entries held
eng.kvMB;                 // what they cost
```

The model forgets what was dropped. If a fact must survive, keep it in the first `sinkTokens` or restate it. The first
few tokens are kept because transformers put a large share of attention on them whatever they contain, and here they are
also the start of the system prompt.

Trimming takes more than slicing the cache:

- **Positions are renumbered.** Exports that take `position_ids` (Qwen2.5 1.5B and Qwen3 1.7B) slice the rotary table to
  the current length, so counting on from the old position fails with `indices element out of data bounds`. The other
  seven measured models derive positions from the mask and the cache length.
- **Keys are re-rotated.** RoPE is applied to the keys before they are cached, so a kept key still carries its old
  position. `trimKV` rotates each one to its new position. This is needed on every model, and skipping it raises no
  error.
- **Only fp32 caches are supported.** `trimKV` throws on a float16 cache.

Six of the nine measured models can trim. The error column compares layer 0's re-rotated keys with a fresh prefill:

| Model | Layers | KV heads x head dim | RoPE | Max relative error |
|---|---|---|---|---|
| Qwen2.5 1.5B | 28 | 2 x 128 | default, 1e6 | 9.6e-8 |
| Qwen3 1.7B | 28 | 8 x 128 | default, 1e6 | 1.0e-7 |
| Llama 3.2 1B | 16 | 8 x 64 | `llama3` rescaled | 1.4e-6 |
| Llama 3.2 3B | 28 | 8 x 128 | `llama3` rescaled | 1.2e-6 |
| Gemma 3 270M | 18 | 1 x 256 | per layer type, 1e6 / 1e4 | 5.8e-7 |
| Gemma 3 1B | 26 | 1 x 256 | per layer type, 1e6 / 1e4 | 1.2e-6 |

For the other three, `trimKV()` throws, `autoTrim` is ignored and `trimBlocked` gives the reason:

| Model | Why it cannot trim | Could it be added? |
|---|---|---|
| Qwen3.5 0.8B | Its recurrent state (`past_recurrent.N`, `[1, 16, 128, 128]`) is a running summary with no entry per token, so there is no middle to drop. | No |
| Aion 2.3B | Its full-attention layers use YaRN, which `ropeTables()` does not implement. | Yes |
| LFM3 1.7B | Its full-attention layers rotate only half of each head (`partial_rotary_factor: 0.5`), which `ropeTables()` does not implement. Its convolution state is not a problem. | Yes |

Fluency after repeated trims and the recall tests are in FINDINGS.md section 6b.

## Worker options

`workbench/worker.mjs`'s `load` adds these on top of the [createEngine options](#createengine-options):

| Option | Default | What it does |
|---|---|---|
| `ep` | `webgpu` | `wasm` for the CPU path with the custom kernel, or `webgpu`. |
| `runtime` | `ort-custom` | The directory under `vendor/` that the CPU path loads its runtime from. |
| `wasmPaths` | `null` | `'installed'` uses `node_modules` instead of `vendor/`. An explicit `{mjs, wasm}` pair overrides both. |
| `bundle` | `ort.jspi.min.mjs` | The onnxruntime-web bundle to import. `load` refuses one that does not match the EP. |
| `threads` | `0` | Thread count. `0` picks `hardwareConcurrency - 2`, capped at 8. |
| `modelBase` | `../model` | The converted model directory. |

## Module API reference

Everything `src/engine.mjs` exports:

| Export | What it is |
|---|---|
| `createEngine(ort, tok, opts)` | Builds a decode engine over an ORT session. See [createEngine options](#createengine-options). |
| `chatFormat(tok, { config, hybrid, system, thinking, date })` | Renders a turn in the model family's chat format. The family comes from the special tokens, because some exports have the wrong `model_type`. |
| `GREEDY` | Greedy settings: `temperature 0, topK 20, topP 1, presencePenalty 0`. |
| `RECOMMENDED_SAMPLING` | The model cards' settings per family, split into `thinking` and `instruct`. |
| `makePicker(s = GREEDY)` | Builds a token picker: temperature, top-k, top-p, presence penalty, optional seed. |
| `DEFAULT_MAX_CONTEXT` | `4096`. |
| `cacheNames(numLayers, layerTypes)` | The cache tensor names a session expects. Pass `config.json`'s `layer_types` for hybrid models; without it every layer is treated as full attention. |
| `kvBytesPerToken(nLayers, kvHeads, headDim)` | KV bytes per token of context, for sizing a budget before a session exists. A live engine reports its own figure. |
| `KV_BYTES_PER_TOKEN` | `kvBytesPerToken()` at Qwen2.5's shape (57,344). Kept for existing callers. |
| `ropeTables(cfg, numLayers, headDim, fallbackTheta)` | Per-layer RoPE inverse frequencies for KV trimming, as `{ inv }`, or `{ reason }` if the schedule is not supported. |
| `hookWasmMemory()` | Wraps `WebAssembly.Memory` and `instantiate*` so the heap can be measured. Call it before the runtime loads. |
| `wasmMems` | The memories those hooks have seen. |
| `heapMB()` | The largest WASM heap seen, in MiB. `0` if `hookWasmMemory()` was not called first. |

`src/engine.d.mts` has the TypeScript declarations. TypeScript finds it from the `./engine.mjs` import with no
configuration:

```ts
import { createEngine, type Engine, type Family } from './engine.mjs';
const eng: Engine = await createEngine(ort, tok, { model, data, ep: 'wasm', config });
```

The declarations are written by hand. `bench/types_check.sh` compares them with the live module and compiles a file of
deliberate mistakes that must fail; run it after changing the API. `ort` and `tok` are typed by the members the engine
uses, so there is no dependency on the onnxruntime-web or `@huggingface/tokenizers` types.

## Other models

**The kernel works for any model that uses `com.microsoft.MatMulNBits`.** It reads `nbits`, `block_size`, `K`, `N` and
`M` from each node. It covers 4-bit and 8-bit weights, column-wise quantization, zero points that are absent or packed
uint8, and block sizes that are a power of two and a multiple of 32 (4-bit) or 16 (8-bit). Anything else falls through
to ORT's original code, which is correct but slow. Shapes from other families were run through ORT to check:

| Shape | Result |
|---|---|
| K=4096, N=512, block 128, 4-bit (Llama-3-8B style) | kernel active, rel err 1.6e-7 |
| K=14336, N=256, block 32, 4-bit + zero points (Mistral MLP style) | kernel active, rel err 5.2e-7 |
| K=3072, N=256, block 64, 8-bit (Phi style) | kernel active, rel err 1.4e-7 |
| K=2048, N=192, block 256, 4-bit, M=5 | kernel active, rel err 1.8e-7 |

**Conversion and chat format are per model:**

| File | What to add |
|---|---|
| `tools/convert.py` | A preset, if the export has one of the faults below. |
| `src/engine.mjs` | A `chatFormat()` branch for a new family, and the same one in `bench/native_ref.py`. |
| `refs/<model>.json` | A reference conversation, written by `bench/native_ref.py`. |

The faults `tools/convert.py` fixes are an fp32 embedding tied to an lm_head that ORT expands into a second copy
(Qwen2.5, Qwen3, Llama 3.2), a tied embedding stored twice (Gemma 3), oversized rotary tables (Qwen3.5, LFM3), and fp16
activations the CPU kernel cannot use (Aion). If your export has none of these, it needs no conversion.

The chat format is written by hand because the engine feeds a conversation incrementally and cannot re-render a Jinja
template each turn. `bench/native_ref.py` compares it with the model's own template, and `bench/check_ref.mjs` checks
the prompts token for token.

The engine reads everything else from the session and `config.json`. Qwen2.5 1.5B and Coder 3B show how far exports can
differ and still run through the same code:

| | 1.5B q4 | Coder 3B q4 |
|---|---|---|
| Attention | ~1,100 decomposed ops | `GroupQueryAttention` |
| q/k/v | three matmuls | one fused `qkv_proj` |
| lm_head | `Transpose(embedding) -> MatMul` | already `MatMulNBits` |
| `position_ids` input | required | absent |
| Layers | 28 | 36 |

## Native apps

This kernel does nothing for a native app. It is wrapped in `#if defined(__wasm_simd128__)`, and native onnxruntime
already has quantized kernels: `core/mlas/lib/platform.cpp` assigns a `QNBitGemmDispatch` for AVX2, AVX2-VNNI, AVX512,
AVX512-VNNI, NEON, RVV and LASX, but not for WebAssembly.

## Extending the WASM with your own C++

**Code that ORT calls** (a kernel, a dispatch table entry) needs no cmake change. `cmake/onnxruntime_mlas.cmake` globs
`${MLAS_SRC_DIR}/wasm_simd/*.cpp` for WebAssembly SIMD builds, so a `.cpp` placed there is compiled in.
`custom/apply_patch.py` shows how to copy a source into place and register it.

**Code that JavaScript calls** needs two edits to `cmake/onnxruntime_webassembly.cmake`: add your source to the glob, and
your symbol to `EXPORTED_FUNCTIONS`.

```cmake
file(GLOB_RECURSE onnxruntime_webassembly_src CONFIGURE_DEPENDS
  "${ONNXRUNTIME_ROOT}/wasm/api.cc"
  "${ONNXRUNTIME_ROOT}/wasm/my_feature.cc"
)
...
string(APPEND EXPORTED_FUNCTIONS ",_my_feature")
```

Give the function C linkage and mark it `EMSCRIPTEN_KEEPALIVE` so the name survives:

```cpp
// onnxruntime/wasm/my_feature.cc
#include <emscripten/emscripten.h>
extern "C" EMSCRIPTEN_KEEPALIVE int my_feature(const float* in, int n, float* out) { /* ... */ }
```

Make those edits in `custom/apply_patch.py` the way it makes the existing ones: check that the anchor appears exactly
once, and keep the C++ in its own file.

Things to know:

- The heap is shared with the model. Qwen2.5 1.5B takes 1.15 GB of the 4 GiB and the 3B takes 2.2 GB.
- The runtime is built with threads, so code that ORT's thread pool can reach must be thread-safe.
- Exceptions are caught only at the ORT C API boundary. One thrown from your own exported function aborts the module.
- Do not add `--enable_wasm_relaxed_simd`. It renames the output to `ort-wasm-relaxedsimd-threaded.*`, which no npm
  bundle loads.

## Upgrading onnxruntime

First check whether the new release has a WebAssembly entry for `QNBitGemmDispatch` in `platform.cpp`. If it does, you
may no longer need this patch.

The change is in these files:

```
custom/matmul_nbits_wasm_simd.h             the kernel: header-only, no ORT dependencies
custom/matmul_nbits_wasm_hook.inc           the fast path inserted into ComputeBUnpacked<float>
custom/matmul_nbits_wasm_includes.inc       the includes
custom/ort-v1.30.0-wasm-matmulnbits.patch   a git patch of the whole change
```

There are two ways to apply it to a new version:

```sh
# By anchor. Tolerates unrelated edits nearby; stops if an anchor or identifier has moved.
python3 custom/apply_patch.py /path/to/onnxruntime

# As an exact patch. Shows which hunks no longer fit.
git -C /path/to/onnxruntime apply --check custom/ort-v1.30.0-wasm-matmulnbits.patch

# Regenerate the patch after moving it:
custom/make_patch.sh /path/to/onnxruntime
```

`custom/matmul_nbits_wasm_hook.inc` lists every identifier it uses from the surrounding function. The `kernel` CI job
re-applies the patch to a fresh v1.30.0 checkout. To rebuild, see [CUSTOM_BUILD.md](CUSTOM_BUILD.md).
