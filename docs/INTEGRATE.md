# Using this in your own web app

What you need, what to host, and what the real limits are. Numbers come from FINDINGS.md, measured on an
Apple M1 Pro (8 cores, 16 GB, Apple `metal-3` GPU).

Start with the quickstart and the pre-ship checklist; the rest is reference for when something behaves
oddly, and most of it exists because it already did.

## Quickstart

```sh
tools/package.sh                    # -> dist/ort-web-custom/ (15 MB), self-contained
```

Copy that directory into your app, then from inside it produce a model to run:

```sh
pip install onnx numpy
python3 tools/convert.py --model qwen3.5-0.8b   # downloads and converts; shards anything over 1.9 GB
python3 tools/convert.py --list                 # every preset: Qwen, Llama 3.2, Gemma 3, LFM3, Aion
```

Serve everything with `Cross-Origin-Opener-Policy: same-origin` and
`Cross-Origin-Embedder-Policy: require-corp`, then wire it up as in "Wiring it up" below. Verified working
from a directory containing nothing but the bundle: 1.5B at 19.3 tok/s and the sharded 3B at 11.6 tok/s on
an 8-core M1 Pro.

## Before you ship

Four things that are easy to get wrong and expensive to debug later. Each is explained in full further
down; this is the checklist.

1. **Derive the bundle from the EP — never configure both.** A mismatch does not fail. `ep: 'wasm'` under
   the JSPI bundle *succeeds while executing stock kernels*: 0.2 tok/s, no error, and it looks exactly
   like the custom kernel not working. Put an assertion in your build:
   `python3 tools/make_tiny_nbits.py && WASM_DIR=runtime node tools/kernel_active.mjs --expect-active`.
2. **Call `dispose()` when you finish with a model.** Each session owns the weights — 1.15 GB for the 1.5B,
   2.2 GB for the 3B — inside a 4 GiB address space. Two live sessions is tight; three throws
   `std::bad_alloc`. If you switch models at runtime, dispose before creating, not after.
3. **Send the COOP/COEP headers.** Without cross-origin isolation `SharedArrayBuffer` is unavailable,
   `numThreads` silently falls back to 1, and you lose roughly 4x — with a console warning and no error.
4. **Test on mobile before relying on it.** Untested here, and the likeliest thing to bite: desktop
   Chromium permits the 1.15–2.2 GB heap these models need, and mobile browsers frequently permit far less.
   An hour on a real device is worth more than any of the numbers in this document.

Two things are open, and neither blocks you:

- **The 1.5B/3B comparison is indicative, not decisive** — three short passages, and the code passage does
  not discriminate at all. See "Which model to pick".
- **KV trimming is verified on all six models that support it**, and the three that do not refuse for
  three different reasons. See "Long conversations, and trimming the KV cache".

## Does this help native (non-web) apps? No.

The kernel is wrapped in `#if defined(__wasm_simd128__)`, so on a native build it compiles to nothing.
That is deliberate, not an oversight: **native onnxruntime already has this**. `MlasIsQNBitGemmAvailable()`
returns true there because `core/mlas/lib/platform.cpp` assigns a `QNBitGemmDispatch` for AVX2, AVX2-VNNI,
AVX512, AVX512-VNNI, NEON, RVV and LASX — and never for WebAssembly. Native therefore takes
`ComputeBPacked`, prepacks the weights once at load, and never reaches the `ComputeBUnpacked` fallback this
patch replaces.

So this fixes a gap that exists only in the WASM build. A native app on the same model already runs fast
(and gets a further ~6x from `accuracy_level=4`, which uses an int8 MLAS path that does nothing in WASM).

The *upstream* fix would be a real `MLAS_QNBIT_GEMM_DISPATCH` for WASM, so weights prepack once instead of
being re-read per call. That was built and measured slower here; see "The MLAS dispatch" below.

## Reusing this in another project

Run `tools/package.sh` and copy one directory. Nothing else from this repo is needed at runtime.

```sh
tools/package.sh                       # -> dist/ort-web-custom/ (15 MB)
tools/package.sh out/ mlas             # the MLAS-dispatch variant instead
```

```
dist/ort-web-custom/
  runtime/ort-wasm-simd-threaded.{mjs,wasm}   the replacement CPU artifact
  engine.mjs                                  decode loop, KV across turns, KV trimming
  patch/                                      everything needed to rebuild or re-base it
  manifest.json                               versions, what it replaces, which bundles load it
  README.md                                   usage, with the artifact hashes
```

Two ways to make the runtime load it:

```js
// 1. Point at it, leaving node_modules alone. Preferred: nothing is mutated, and two projects on the
//    same machine can use different artifacts.
ort.env.wasm.wasmPaths = {
  mjs:  new URL('./runtime/ort-wasm-simd-threaded.mjs',  import.meta.url).href,
  wasm: new URL('./runtime/ort-wasm-simd-threaded.wasm', import.meta.url).href,
};
```

```sh
# 2. Swap it into node_modules. Simpler for a quick trial; keeps .npm backups and restores cleanly.
patch/install.sh <dir-containing-the-artifact>
patch/install.sh restore
```

The model is deliberately not in the bundle: it is 1–2 GB and you should host your own copy. Generate it
with `tools/convert.py` (below).

## Extending the WASM with your own C++

If your build needs to contain more than onnxruntime, there are two mechanisms, and which one you want
depends on whether JavaScript has to call your code directly.

### Code ORT already calls: drop a file in, no cmake change

`cmake/onnxruntime_mlas.cmake` globs `${MLAS_SRC_DIR}/wasm_simd/*.cpp` for WebAssembly SIMD builds, so any
`.cpp` placed there is compiled in automatically. It is the cheapest thing to maintain because there is no
cmake anchor to re-base when onnxruntime moves.

Use it for anything reached through an existing ORT or MLAS entry point: a kernel, a dispatch table entry,
a faster implementation of something already called. `custom/apply_patch.py` shows the pattern — copy the
source into place, then splice a registration into the one file that needs to know about it.

### Code JavaScript calls: two cmake anchors

The wasm executable does **not** glob. `cmake/onnxruntime_webassembly.cmake` builds it from exactly one
source:

```cmake
file(GLOB_RECURSE onnxruntime_webassembly_src CONFIGURE_DEPENDS
  "${ONNXRUNTIME_ROOT}/wasm/api.cc"
)
add_executable(onnxruntime_webassembly ${onnxruntime_webassembly_src})
```

and its JS-visible surface is an explicit list:

```cmake
set(EXPORTED_FUNCTIONS "_malloc,_free")
if (onnxruntime_USE_JSEP)
  string(APPEND EXPORTED_FUNCTIONS ",_JsepOutput,_JsepGetNodeName")
endif()
...
target_link_options(onnxruntime_webassembly PRIVATE
  "SHELL:-s EXPORTED_FUNCTIONS=${EXPORTED_FUNCTIONS}"
  "SHELL:-s MAXIMUM_MEMORY=${MAXIMUM_MEMORY}"   # 4294967296
  "SHELL:-s ALLOW_MEMORY_GROWTH=1"
)
```

So adding a JS-callable function of your own means two edits to that file: append your source to the glob
(or to `add_executable`), and append your symbol to `EXPORTED_FUNCTIONS`. Mark the function
`EMSCRIPTEN_KEEPALIVE` and give it C linkage so the name survives:

```cpp
// onnxruntime/wasm/my_feature.cc
#include <emscripten/emscripten.h>
extern "C" EMSCRIPTEN_KEEPALIVE int my_feature(const float* in, int n, float* out) { /* ... */ }
```

```cmake
file(GLOB_RECURSE onnxruntime_webassembly_src CONFIGURE_DEPENDS
  "${ONNXRUNTIME_ROOT}/wasm/api.cc"
  "${ONNXRUNTIME_ROOT}/wasm/my_feature.cc"
)
...
string(APPEND EXPORTED_FUNCTIONS ",_my_feature")
```

Then call it as `ort.env.wasm.__ortwasm._my_feature(...)`, or reach the module however your build exposes
it, passing pointers into the shared heap via `_malloc` and the `HEAP*` views.

Extend `custom/apply_patch.py` to apply those two edits the way it applies the existing ones: assert the
anchor appears exactly once, fail loudly if it does not, and keep the C++ itself in a `.inc` file rather
than a string so it stays reviewable. That is the whole reason the hook lives in
`matmul_nbits_wasm_hook.inc` rather than inside the script.

### Things worth knowing before you do

- **The address space is 4 GiB and it is already shared.** `MAXIMUM_MEMORY` is 4294967296 with
  `ALLOW_MEMORY_GROWTH=1`. Qwen2.5 1.5B occupies 1.15 GB of that and the 3B 2.2 GB, so budget your own
  allocations against what is left, not against 4 GiB.
- **Threads are real.** The artifact is built with `--enable_wasm_threads`, so your code runs under
  pthreads with a `SharedArrayBuffer` heap. Anything you add must be thread-safe if ORT's pool can reach it.
- **Exceptions are caught only at the ORT C API boundary** (`--enable_wasm_api_exception_catching`).
  Throwing from your own exported function unwinds past that boundary and aborts the module.
- **Do not add `--enable_wasm_relaxed_simd`.** It renames the artifact to
  `ort-wasm-relaxedsimd-threaded.*`, which no npm bundle requests, so the swap silently stops applying.
- **Rebuilds are cheap after the first.** ~20 minutes cold on an 8-core M1 Pro; with ccache warm and one
  translation unit changed, minutes. `custom/build_ort_wasm.sh` passes `--use_cache`, without which ORT
  wires no compiler launcher and the cache is inert.

## What to host

Four kinds of file. One you build once, the rest you generate from the model.

| | Where it comes from | Size |
|---|---|---|
| `ort-wasm-simd-threaded.{mjs,wasm}` | `tools/package.sh`, or `vendor/ort-custom/` | 15 MB |
| `model.onnx` | `tools/convert.py` | 1.1 MB (0.25 MB for the 3B) |
| `model.onnx_data`, or `model.onnx_data.N` | `tools/convert.py`, then `tools/shard_external.py` | 1.07 GiB (2.14 GB for the 3B) |
| `model.json` | written by both of the above | a few hundred bytes |

`model.json` lists the weight files. It exists so the client never has to parse the ONNX protobuf to
discover them, and so it never has to probe for a manifest that might not be there:

```json
{ "externalData": ["model.onnx_data.0", "model.onnx_data.1", "model.onnx_data.2"], "total": 2296365056 }
```

Read it, fetch what it names, and hand `createEngine` an array of `{path, data}`. That one code path
serves both a single-file 1.5B and a sharded 3B.
| `tokenizer.json`, `tokenizer_config.json` | fetched by `tools/convert.py` | 7 MB |

### Pulling the model

`tools/convert.py` downloads the upstream export and rewrites it. It does **not** ship the model; Qwen2.5
1.5B Instruct is Apache 2.0 and onnxruntime-web is MIT, but you host your own copy.

```sh
pip install onnx numpy
python3 tools/convert.py                 # downloads model_q4.onnx (1.8 GB), writes model/ (1.07 GiB)
```

For an export that already ships a quantized lm_head as its own tensor — the onnxruntime-genai shape, with
`GroupQueryAttention` and a fused `qkv_proj` — there is nothing to tie, and only the fp32 embedding needs
converting:

```sh
python3 tools/convert.py --embed-only --src cache/coder3b/model_q4.onnx --out model-3b
```

`convert.py` fails loudly rather than guessing: if it cannot find `Transpose(model.embed_tokens.weight)` it
tells you to try `--embed-only`, and if `--embed-only` finds no `Gather` on the embedding it stops.

It fetches `onnx/model_q4.onnx` from `huggingface.co/onnx-community/Qwen2.5-1.5B-Instruct`, quantizes the
fp32 embedding to one 8-bit block-quantized tensor, points both the embedding `Gather` and the lm_head at
that same tensor, and writes external data. Needs ~2.5 GB RAM and ~3 GB free disk during the run.

Then serve `model/` from your own origin. Both files must sit together, because `model.onnx` references
`model.onnx_data` by relative path.

To check the copy you are about to ship:

```sh
pip install onnxruntime tokenizers
python3 tools/verify.py                  # expect 32/32 greedy, top-1 1.000, mean KL 0.0002
```

## Serving requirements

The CPU path uses threads, which need `SharedArrayBuffer`, which needs cross-origin isolation. Send on
every response (`serve.py` does this):

```
Cross-Origin-Opener-Policy: same-origin
Cross-Origin-Embedder-Policy: require-corp
```

Without these, `ort.env.wasm.numThreads` silently falls back to 1 — you get ~5 tok/s instead of ~21, with
a console warning and no error. Also serve `.wasm` as `application/wasm` and `.mjs` as `text/javascript`.

## Wiring it up

Run ORT in a Worker so the UI thread never blocks. `workbench/worker.mjs` is a working example; the parts
that matter:

```js
// 1. Pick the bundle that matches your EP. This is not cosmetic -- see the trap below.
const ort = await import('onnxruntime-web/dist/ort.wasm.min.mjs');   // CPU
// const ort = await import('onnxruntime-web/dist/ort.jspi.min.mjs'); // WebGPU

// 2. Point at the custom artifact, if you are not swapping it into node_modules.
ort.env.wasm.wasmPaths = {
  mjs:  new URL('./ort-custom/ort-wasm-simd-threaded.mjs',  import.meta.url).href,
  wasm: new URL('./ort-custom/ort-wasm-simd-threaded.wasm', import.meta.url).href,
};

// 3. Threads: leave two cores free. Measured on an M1 Pro (6 performance + 2 efficiency), 6 threads gave
//    20.8 tok/s and 8 gave 18.6, because the kernel's column split waits on its slowest task.
ort.env.wasm.numThreads = Math.max(1, Math.min(navigator.hardwareConcurrency - 2, 8));

// 4. External data. A Blob is accepted by the JSPI build and is the tidier thing to pass, but on the
//    WebGPU EP it makes no measurable difference: see "what a Blob does and does not buy you" below.
const model = new Uint8Array(await (await fetch('model/model.onnx')).arrayBuffer());
const res   = await fetch('model/model.onnx_data');
const data  = isJspi ? await res.blob() : new Uint8Array(await res.arrayBuffer());

const sess = await ort.InferenceSession.create(model, {
  executionProviders: ['wasm'],                       // or 'webgpu'
  externalData: [{ path: 'model.onnx_data', data }],
});
```

`src/engine.mjs` is a ~100-line greedy decode loop over that session, with a KV cache across turns, and
runs unchanged in Node, a page or a Worker. Copy it or write your own.

### createEngine options

```js
createEngine(ort, tokenizer, {
  model,                  // Uint8Array of model.onnx
  data,                   // Uint8Array of model.onnx_data, a Blob, or (Node, >2 GiB) a path string
  ep,                     // 'wasm' | 'webgpu'

  config,                 // the model's config.json, parsed. Gives the layer count and, for Qwen3.5, which
                          // layers are linear attention -- needed before the session exists, because
                          // preferredOutputLocation is a create-time option -- and the RoPE layout that
                          // trimming re-rotates with. A mismatch warns.
  numLayers,              // only if you pass no config
  thinking: false,        // Qwen3 / Qwen3.5 / LFM3: open a <think> block before each answer
  system,                 // system prompt; Qwen2.5's default is used only for Qwen2.5. Gemma has no
                          // system role, so its template folds this into the first user turn
  date,                   // the date Llama 3.2's and Aion's templates print (Date or 'YYYY-MM-DD'); today
  sampling: GREEDY,       // { temperature, topK, topP, presencePenalty, seed }; temperature 0 = greedy
  kvOnGpu: false,         // WebGPU only: keep the KV cache in device memory
  kvDtype: 'auto',        // read off the session; override only if you must
  maxContext: 4096,       // hard ceiling; step() throws past it
  keepLogits: false,      // copy full logits out of each step, for reference diffing

  autoTrim: false,        // trim the KV cache instead of throwing at maxContext
  sinkTokens: 32,         // entries kept from the front when trimming
  recentTokens: 3072,     // entries kept from the back
  trimAt: 3686,           // cache length that triggers an automatic trim
  ropeTheta,              // fallback only; per-layer RoPE comes from config (see ropeTables)
})
```

Returned: `step`, `generate`, `chatTurn`, `reset`, `decode`, `splitReply`, `turnIds`, `closeIds`, `trimKV`,
`dispose`, `cacheTensor`; the read-only `ctx`, `cacheLen`, `kvMB`, `maxContext`, `kvDtype`, `layers`, `hybrid`,
`canTrim`, `trimBlocked` (why not, when it cannot), `family`, `recommendedSampling`; and a settable `sampling`.
`chatFormat(tokenizer, opts)` and `ropeTables(config, layers, headDim)` are exported on their own.

- `chatTurn(text, maxNew, onToken, { sampling })` throws an error with `code: 'CONTEXT_FULL'` *before*
  starting a turn that could overrun `maxContext`, rather than failing halfway through it.
- `splitReply(ids)` separates a thinking block from the answer, and is safe to call on a partial turn
  while streaming.
- `recommendedSampling` is the model card's setting for the model and mode: Qwen3's card warns that greedy
  decoding with thinking on can repeat endlessly. Reference checks always pass `GREEDY` explicitly.
- **Some models cannot be trimmed.** Hybrids (Qwen3.5, LFM3) hold a convolution or linear-attention state
  that summarises the whole context, and Aion's full-attention layers use YaRN RoPE, which the re-rotation
  does not reproduce. For these `trimKV()` throws, `autoTrim` is ignored and `trimBlocked` says why. Call
  `reset()` when the context fills.

**Call `dispose()` when you are done with a model.** Each session owns the weights — 1.15 GB for the 1.5B,
2.2 GB for the 3B — inside a 4 GiB address space. Two live sessions is tight and three throws
`std::bad_alloc`. If your app switches models at runtime, dispose the old engine before creating the new
one rather than relying on garbage collection.

Trimming re-rotates the retained keys, so it needs each layer's RoPE frequencies. `ropeTables()` reads them
from `config.json`: a different base per layer type (Gemma 3's sliding and global layers), and Llama 3.x's
`llama3` frequency schedule. `bench/kv_trim.mjs --rotation` checks the result against a fresh prefill at
layer 0, whose keys depend only on token and position; a wrong base fails it by orders of magnitude.

### Where the model bytes actually live (it is not MEMFS)

Worth settling, because "the model goes into MEMFS" is a common assumption and it is wrong for this path.
Emscripten can mount a virtual in-memory filesystem, and files written there occupy heap that is never
returned until unlinked — which would be a real problem for a 1.07 GiB weights file.

onnxruntime-web does not use it. Checked against the shipped package:

- `ort.wasm.min.mjs` and `ort.jspi.min.mjs` contain **no** `FS.writeFile`, `FS_createDataFile` or `MEMFS`
  references at all;
- the wasm glue (`ort-wasm-simd-threaded.mjs`) links **no JS filesystem** — no `MEMFS`, `NODEFS`,
  `WORKERFS` or `FS_createPath`;
- external data reaches the runtime through `_malloc` plus `_OrtCreateSession`, i.e. a plain heap
  allocation the session owns.

So there is no MEMFS copy to avoid, and nothing to unlink after loading. Where the weights end up is
decided entirely by the execution provider:

| | WebGPU EP | WASM CPU EP |
|---|---|---|
| Weights end up in | GPU device memory | the WASM heap |
| WASM heap after load | 23 MB | 1,154 MB |
| Can you avoid it? | n/a | No — the CPU kernels read the weights from the heap |

### Which bundle in production

Two, chosen at runtime. There is no single bundle that covers both paths.

| Bundle | EP | `.wasm` downloaded | Heap after load | Speed (M1 Pro) |
|---|---|---|---|---|
| **`ort.jspi.min.mjs`** | WebGPU | **16.0 MB** | 23 MB | 26.6 tok/s |
| `ort.webgpu.min.mjs` | WebGPU | 25.5 MB | 23 MB | 26.4 tok/s |
| **`ort.wasm.min.mjs`** | WASM CPU | 15.1 MB (custom) | 1,154 MB | 20.8 tok/s |
| `ort.min.mjs` (bare import) | JSEP | 27.0 MB | — | **rejects this model** |

**Primary: `ort.jspi.min.mjs` with the WebGPU EP.** Fastest, and the weights live on the device so the WASM
heap stays at 23 MB.

**Fallback: `ort.wasm.min.mjs` with the WASM CPU EP**, when `navigator.gpu.requestAdapter()` returns null.
This is the path the custom kernel exists for; without it this fallback is 0.2 tok/s and unusable.

**`ort.webgpu.min.mjs` is not worth defaulting to.** Measured head to head against JSPI on the same model
and GPU, it is identical on correctness (8/8), heap (23 MB baseline, 82 MB peak) and speed (26.4 vs
26.6 tok/s) — the difference is that Asyncify's transform makes its `.wasm` **9.5 MB larger**. Keep it only
as a middle fallback if you meet browsers that have WebGPU but not JSPI. We could not test that case: the
V8 flags for disabling JSPI had no effect on the Chromium used here, so the claim that JSPI-less browsers
need this fallback is untested, not verified.

**Never `ort.min.mjs`**, which is what a bare `import 'onnxruntime-web'` resolves to. It is the deprecated
JSEP build and fails session creation outright on the 8-bit lm_head with
`Only 2b and 4b quantization is supported for MatMulNBits op`.

Selection sketch:

```js
const adapter = navigator.gpu ? await navigator.gpu.requestAdapter() : null;
const [bundle, ep] = adapter
  ? ['ort.jspi.min.mjs', 'webgpu']
  : ['ort.wasm.min.mjs', 'wasm'];
```

Decide inside the Worker, and keep the pairing together — the two must always move as a unit, for the
reason below.

### What a Blob does and does not buy you

Earlier notes in this repo said that passing external data as a `Blob` is *what keeps* the WASM heap at
23 MB on WebGPU, and that this is JSPI-only. Measured head to head, that is not what happens:
`ort.webgpu.min.mjs` was handed a plain 1.07 GiB `Uint8Array` and still reported a 23 MB baseline heap and
an 82 MB peak, the same as the JSPI run given a `Blob`.

The WebGPU EP uploads the weights to the device and releases the staging either way. So:

- On **WebGPU**, pass whichever is convenient. It does not change the heap.
- On the **WASM CPU** path the weights must live in the heap, because the CPU kernels read them there.
  1.15 GB is the floor and no external-data form avoids it.

Worth knowing because it removes a reason people pick JSPI. Pick it for the 9.5 MB smaller `.wasm`, not
for memory.

### Keep the bundle and the EP paired — by construction, not by discipline

This is the one mistake that will cost you real time. `executionProviders: ['wasm']` under the JSPI bundle
**succeeds and silently runs stock kernels**: you see 0.2 tok/s, no error, and conclude the custom kernel
does not work. The next section explains why.

Do not make them two independent settings and rely on getting it right. The workbench originally did
exactly that — an EP dropdown and a bundle dropdown — and the default combination after switching the EP
to WASM was invalid, which surfaced as a *disabled text box* rather than anything that pointed at the
cause. Derive one from the other instead:

```js
const BUNDLES_FOR = {
  webgpu: ['ort.jspi.min.mjs', 'ort.webgpu.min.mjs'],
  wasm:   ['ort.wasm.min.mjs'],
};
const bundle = BUNDLES_FOR[ep][0];          // or validate a caller-supplied one against the list
```

`workbench/worker.mjs` also throws on a mismatch, as a backstop for programmatic callers, and
`bench/kernel_active.mjs --expect-active` asserts the custom kernel really ran. Keep at least one of those
in your own build: a silent fallback to stock kernels looks exactly like the kernel not working.

### The trap that will cost you an afternoon

Each npm bundle requests a **differently named** `.wasm`:

| Bundle | Artifact it loads |
|---|---|
| `ort.wasm.min.mjs`, `ort.node.min.mjs` | `ort-wasm-simd-threaded.wasm` ← the one this repo replaces |
| `ort.jspi.min.mjs` | `ort-wasm-simd-threaded.jspi.wasm` |
| `ort.webgpu.min.mjs` | `ort-wasm-simd-threaded.asyncify.wasm` |
| `ort.min.mjs` (bare `import 'onnxruntime-web'`) | `ort-wasm-simd-threaded.jsep.wasm` |

The WASM CPU EP runs perfectly well *inside* the JSPI artifact. So `executionProviders: ['wasm']` with the
JSPI bundle **succeeds, and silently executes stock kernels** — you see 0.2 tok/s and conclude the kernel
does not work. `workbench/worker.mjs` refuses that combination; do the same, or assert the kernel is live:

```sh
python3 bench/make_tiny_nbits.py
WASM_DIR=vendor/ort-custom node bench/kernel_active.mjs --expect-active   # must print ACTIVE
```

Also note the bare `import 'onnxruntime-web'` resolves to the deprecated JSEP build, which **rejects the
8-bit lm_head** outright (`Only 2b and 4b quantization is supported for MatMulNBits op`).

## Tunables

Everything an embedding project needs to vary, in one place. Nothing here is a compile-time choice: the
address model, the runtime artifact, the model and the memory budget are all set by the caller, so a
project built on this runtime configures it rather than forking it.

**Runtime and address model** &mdash; `workbench/worker.mjs`'s `load`, or set directly on `ort.env` when
driving `createEngine` yourself.

| Knob | Default | What it selects |
|---|---|---|
| `ep` | `webgpu` | `wasm` for the CPU path with the custom kernel, or `webgpu`. |
| `runtime` | `ort-custom` | Which prebuilt runtime under `vendor/` the WASM CPU path loads, **by directory name**. `ort-custom` is the wasm32 build shipped here. A build with a different address model or tuning is selected by naming its directory; the worker does not care which, so a 64-bit build drops in without changing this code. |
| `wasmPaths` | `null` | `'installed'` uses `node_modules` instead of `vendor/` (note that `custom/install.sh` may have overwritten it). An explicit `{mjs, wasm}` pair overrides everything. |
| `bundle` | `ort.jspi.min.mjs` | Which onnxruntime-web bundle to import. The CPU EP must run under a bundle that loads the CPU `.wasm` artifact, and `load` refuses the mismatch rather than silently running stock kernels. |
| `threads` | auto | ORT's thread pool. `0` picks `hardwareConcurrency - 2`, capped at 8, because work handed to an efficiency core holds up the whole column split. |

**Model**

| Knob | Default | What it selects |
|---|---|---|
| `modelBase` | `../model` | The converted model directory. Model choice is a runtime input, not a build-time one, so a picker can switch models per device or per task. |
| `config` | read from disk | `config.json`. Supplies the layer count and, for hybrids, `layer_types`, which decides the cache layout. |
| `numLayers` | from `config` | Override when the config is absent or wrong. |

**Memory and context** &mdash; the knobs that decide whether a long context fits.

| Knob | Default | What it selects |
|---|---|---|
| `maxContext` | 4096 | Context ceiling. KV cost is `kvBytesPerToken` times this, and a live engine reports its own `kvBytesPerToken` from the real shapes. |
| `autoTrim` | `false` | Trim the KV cache with per-layer RoPE re-rotation instead of refusing a full context. |
| `trimAt` / `recentTokens` / `sinkTokens` | 90% / 75% / 32 | When trimming starts, how much recent context survives, and how many leading tokens are pinned. |
| `kvDtype` | `auto` | `auto` reads the dtype off the session, so one engine serves an fp32 and an fp16 export; `float32` or `float16` force it. |
| `kvOnGpu` | `false` | Keep the cache on the device under WebGPU. |
| `keepLogits` | `false` | Return the full logit vector per step. Needed to diff against a reference; costs a copy per token. |

**Generation**

| Knob | Default | What it selects |
|---|---|---|
| `sampling` | `GREEDY` | Per call, or per engine. `RECOMMENDED_SAMPLING` carries the model cards' own settings. |
| `thinking` | `false` | Reasoning before the answer, where the family supports it. |
| `system`, `date` | none | System block, and the date templates that print one will use. |

The one thing deliberately *not* tunable is which kernel services `MatMulNBits`: that is a property of the
runtime artifact you point `runtime` at, and it is observable rather than configurable &mdash; the kernel
announces itself in ORT's log, and `bench/kernel_active.mjs` checks for exactly that line.

## Module API reference

Everything `src/engine.mjs` exports. `createEngine` is the entry point and has its own section above
([createEngine options](#createengine-options)); the rest are the helpers it is built from, exported
because an app that drives decoding itself needs the same answers.

The module is plain ESM, but it ships `src/engine.d.mts` beside it, so this table has a checkable form.
The name matters: TypeScript resolves `engine.mjs` to `engine.d.mts` specifically, and `engine.d.ts`
would be ignored without a `types` entry pointing at it. `tools/package.sh` copies both into the bundle,
so a consumer who imports `./engine.mjs` gets the types with no configuration.

```ts
import { createEngine, type Engine, type Family } from './engine.mjs';
const eng: Engine = await createEngine(ort, tok, { model, data, ep: 'wasm', config });
```

The declarations are hand-written against the implementation rather than generated, which means they can
drift. Two things hold them honest, both worth re-running after a change to the engine's surface: every
export and every engine member is checked against the live object, and a file of deliberate misuses is
compiled with `@ts-expect-error` on each, so a declaration that has quietly widened to `any` fails rather
than passing silently. `ort` and `tok` are typed structurally, by the members the engine actually touches,
so no dependency on onnxruntime-web's or `@huggingface/tokenizers`' own types is created -- passing the
real modules satisfies them.

`ropeTables` returns a discriminated union (`{ inv }` or `{ reason }`), so the compiler makes you narrow
on `reason` before reading `inv`. That is deliberate: it is the extension point for a new RoPE variant,
and the failure it guards against is silent.

**Engine**

| Export | What it is |
|---|---|
| `createEngine(ort, tok, opts)` | builds a decode engine over an ORT session. See [createEngine options](#createengine-options). |

**Prompting and sampling**

| Export | What it is |
|---|---|
| `chatFormat(tok, { config, hybrid, system, thinking, date })` | renders a turn in the model family's chat format, recognised by special tokens rather than by `model_type` (some exports mislabel it). |
| `GREEDY` | frozen greedy settings: `temperature 0, topK 20, topP 1, presencePenalty 0`. |
| `RECOMMENDED_SAMPLING` | the model cards' own settings per family, split `thinking` / `instruct`. Qwen3's card warns that greedy decoding in thinking mode can produce endless repetition, so prefer this over `GREEDY` for thinking models. |
| `makePicker(s = GREEDY)` | builds a token picker from a sampling config: temperature, top-k, top-p, presence penalty, optional seed for reproducibility. |

**Context and cache**

| Export | What it is |
|---|---|
| `DEFAULT_MAX_CONTEXT` | `4096`. |
| `cacheNames(numLayers, layerTypes)` | the cache tensor names a session expects. Pass `config.json`'s `layer_types` for hybrid models so linear-attention layers get `past_conv.N` / `past_recurrent.N` instead of KV names; without it every layer is treated as full attention. |
| `kvBytesPerToken(nLayers, kvHeads, headDim)` | KV bytes per token of context, for sizing a budget before a session exists. A live engine reports its own figure from the real shapes — prefer that. |
| `KV_BYTES_PER_TOKEN` | `kvBytesPerToken()` at Qwen2.5's shape (57,344). Kept for existing callers; new code should call the function with the model's own numbers. |
| `ropeTables(cfg, numLayers, headDim, fallbackTheta)` | per-layer RoPE sin/cos tables, which is what makes KV trimming re-rotate correctly. |

**Heap measurement**

| Export | What it is |
|---|---|
| `hookWasmMemory()` | wraps `WebAssembly.Memory` and `instantiate*` so allocated memories can be found. **Call it before the runtime loads** — it cannot see memories created earlier. |
| `wasmMems` | the array those hooks collect. |
| `heapMB()` | the largest WASM heap seen, in MiB. `0` if `hookWasmMemory()` was never called, which is the usual reason this reads zero. |

## Does this work for other models?

The speed and memory wins are **general**. The glue around them is **model-specific**. Neither has anything
to do with MEMFS, and the `Blob` is not the mechanism either — see the section above.

### General: the kernel, and where the weights live

**The kernel keys off the operator, not the model.** It reads `nbits`, `block_size`, `K`, `N` and `M` from
each `MatMulNBits` node and has no shape constants in it. Any ONNX model that uses
`com.microsoft.MatMulNBits` on the WASM CPU path gets the speedup, with no changes. Verified by running it
through ORT on shapes from other families:

| Shape | Result |
|---|---|
| K=4096, N=512, block 128, 4-bit (Llama-3-8B style) | kernel active, rel err 1.6e-7 |
| K=14336, N=256, block 32, 4-bit + zero points (Mistral MLP style) | kernel active, rel err 5.2e-7 |
| K=3072, N=256, block 64, 8-bit (Phi style) | kernel active, rel err 1.4e-7 |
| K=2048, N=192, block 256, 4-bit, M=5 | kernel active, rel err 1.8e-7 |

Coverage is `bits ∈ {4, 8}`, `block_size` a power of two that is a multiple of 32 (4-bit) or 16 (8-bit),
column-wise quantization, and an absent or packed-uint8 zero point. Anything outside that falls through to
ORT's original code and still produces correct results, just slowly.

**The 23 MB heap on WebGPU is a property of the EP, not of this model.** The WebGPU EP uploads weights to
the device and frees the staging, so any model loaded that way keeps the WASM heap small. On the WASM CPU
path the weights must live in the heap for any model, because the CPU kernels read them there.

### Model-specific: the conversion and the decode loop

| File | What is model-specific | If you add a model |
|---|---|---|
| `tools/convert.py` | one preset per export: which fault it has (`tie8`, `embed-only`, `keep`, `fp32`) | Add a preset; write a mode only for a new fault |
| `src/engine.mjs` | `chatFormat()`: the chat format of each family (Qwen, LFM3, Llama 3, Gemma 3, Aion) | Add a branch, and the same one in `bench/native_ref.py` |
| `refs/<model>.json` | a native-onnxruntime conversation for that model | `bench/native_ref.py` writes it |

Everything else the engine needs it reads off the session and `config.json`: which cache tensors exist
(attention KV, convolution state, recurrent state), their shapes and dtype, whether the model takes
`position_ids` or `num_logits_to_keep`, and the RoPE layout used for trimming. Ten models from five
families run through the same code (docs/FINDINGS.md sections 9 and 10).

`tools/convert.py` fixes packaging faults, and you may not need it at all. The original one is an fp32
embedding that is more than half the file, tied to an lm_head expressed as a Transpose that ORT folds into a
second copy (Qwen2.5, Qwen3, Llama 3.2). Others: a tied embedding stored twice (Gemma 3), oversized rotary
tables (Qwen3.5, LFM3), and fp16 activations the CPU kernel cannot use (Aion). If your model's export has
none of these, convert nothing; the kernel does not care how the model was produced.

The chat format is the one thing written by hand, because the engine feeds a conversation incrementally
and cannot re-render a Jinja template per turn. Two checks keep it honest: `bench/native_ref.py` renders
the model's own `chat_template` with jinja2 and compares, and `bench/check_ref.mjs` checks that
`chatFormat()` reproduces the reference's prompts token for token.

### What actually limits which models fit

On the **WASM CPU** path the weights live in a wasm32 address space capped at 4 GiB, so model size binds:

| Model | Converted | Heap after load | Decode, 6 threads | Verdict |
|---|---|---|---|---|
| Qwen2.5 1.5B Instruct | 1.07 GiB | 1,154 MB | 20.8 tok/s | **measured**, ~2.6 GiB spare |
| Qwen2.5 Coder 3B Instruct | 2.14 GB | 2,207 MB | 11.4 tok/s | **measured**, ~1.6 GiB spare |
| Llama 3.2 3B Instruct | 2.16 GiB | 2,384 MB (after a 4-turn check) | 6.4 tok/s at 450 tokens of context | **measured**, ~1.6 GiB spare |
| A ~7B 4-bit export | ~4 GB | — | — | does not fit |

The 3B rows are measurements; the 7B row is arithmetic. An MLAS-dispatch build would not fit the 3B
either, since prepacking adds roughly +1.3 GB at that size.

On **WebGPU** the ceiling is GPU memory rather than the 4 GiB cap, so larger models are more plausible —
but nothing above 1.5B has been measured there, and the 3B is currently blocked by the fetch limit below.

### A second model in practice: what actually differed

Adding Qwen2.5 Coder 3B is a useful worked example, because almost nothing about it matched the 1.5B:

| | 1.5B q4 | Coder 3B q4 |
|---|---|---|
| Attention | ~1,100 decomposed ops | `GroupQueryAttention` |
| q/k/v | three matmuls | one fused `qkv_proj` |
| lm_head | `Transpose(embedding) -> MatMul` | already `MatMulNBits` |
| `position_ids` input | required | **absent** |
| Layers | 28 | 36 |
| Conversion | `tools/convert.py` | `tools/convert.py --embed-only` |

The engine absorbs all of that by asking the session rather than assuming: it sends `position_ids` only if
the model declares it, and reads the layer count off the declared `past_key_values` inputs. The one thing
it cannot infer is `numLayers`, because `preferredOutputLocation` must be set *before* the session exists —
pass it, and a mismatch warns rather than silently leaving part of the KV cache on the CPU.

What did need writing was a second conversion mode. `--embed-only` quantizes just the fp32 embedding and
leaves an already-quantized lm_head alone; the tied rewrite has nothing to tie in that export. The fault it
fixes is the same one in both: an fp32 embedding, 933 MB in the 1.5B and 1,187 MB in the 3B.

## Which model to pick

Both run in the browser on both execution providers. The 3B costs roughly double the memory and half the
CPU speed for about 12% lower perplexity.

| | Qwen2.5 1.5B Instruct | Qwen2.5 Coder 3B Instruct |
|---|---|---|
| Converted weights | 1.07 GiB | 2.14 GB (3 shards) |
| WASM CPU: heap / decode | 1,154 MB / 20.8 tok/s | 2,226 MB / 12.4 tok/s |
| WebGPU: heap / decode | 23 MB / 25.5 tok/s | 16 MB / 22.5 tok/s |
| Mean cross-entropy, 3 passages | 2.237 | **2.119** |
| Layers / KV per token | 28 / 56 KB | 36 / 72 KB |

Measured with `bench/compare_models.mjs`, which scores both models on the *same* held-out text —
greedy-token matching cannot compare two different models, because there is no shared reference
continuation, but cross-entropy on identical input is directly comparable.

| Passage | 1.5B | Coder 3B |
|---|---|---|
| prose | 1.922 (ppl 6.8, top-1 54%) | **1.862** (ppl 6.4, top-1 47%) |
| code | 0.325 (ppl 1.4, top-1 92%) | **0.316** (ppl 1.4, top-1 92%) |
| technical | 4.464 (ppl 86.8, top-1 22%) | **4.180** (ppl 65.4, top-1 20%) |

**Treat this as indicative, not decisive.** Three short passages is not an evaluation, and two results in
it actively warn against over-reading:

- **The code passage does not discriminate** (0.325 vs 0.316, both 92% top-1). A textbook binary search is
  too predictable to separate a code-tuned model from a general one — so this says nothing about whether
  the 3B is actually better at the thing it was tuned for.
- **The 3B has *lower* greedy top-1 on prose despite better cross-entropy** (47% vs 54%). Better-calibrated
  distribution, more argmax disagreement. If you decode greedily, a better CE does not automatically mean
  better output.

On that evidence the 1.5B is the better default on the CPU path: 12% perplexity is a thin return for 2x
memory and 2x latency, and on WebGPU the two are close enough on speed that the choice is about GPU memory
and output quality rather than throughput. Pick on your own task before committing.

## The limits, stated honestly

This is not "no memory or quality constraints". It is bounded and measured:

| | WebGPU (1.5B) | WASM CPU (1.5B) | WASM CPU (3B) |
|---|---|---|---|
| Speed, short context | 25.5 tok/s | 20.8 tok/s (6 threads) | 11.4 tok/s (6 threads) |
| Speed at longer context | 18.4 at ~750 | 12.6 at ~1,475 | 9.0 at ~770 |
| WASM heap after load | 23 MB | **1,154 MB** | **2,207 MB** |
| Heap over a long chat | flat (82 MB) | steps with context, then flat | steps to 2,401 MB, then flat |
| Where the weights live | GPU memory (~1.5 GB) | the WASM heap | the WASM heap |

- **wasm32 caps the address space at 4 GiB.** The CPU path spends 1.15 GB of that on weights before the
  first token, leaving ~2.6 GiB. That is comfortable on desktop and **risky on mobile**, where browsers
  often permit far less. Untested there.
- **Quality is not a constraint.** The kernel matches ORT's own dequantize-then-SGEMM to within float32
  rounding (argmax agreement 1.0000 over 5,013,888 logits), and the quantized model scores top-1 1.0000,
  mean KL 7.9e-5 against an exact fp32 reference. FINDINGS.md section 5.
- **Context is capped at 4,096 tokens** (`DEFAULT_MAX_CONTEXT`), costing 224 MB of KV at 56 KB/token for
  the 1.5B and 295 MB at 72 KB/token for the 3B. Qwen2.5 allows 32,768, which does not fit. Past the cap
  the engine throws a legible error rather than dying mid-reply — or trims, with `autoTrim`.
- **WebGPU needs ~1.5 GB of free GPU memory.** On integrated GPUs that comes out of system RAM.
- **q4f16 does not work**: garbage on WebGPU (upstream bug, reproduced on the stock export too) and slower
  than fp32 on CPU. FINDINGS.md section 7.

## The MLAS dispatch: built, and slower here

**What it is, plainly.** ORT's internal maths library, MLAS, has a plug-in slot for quantized matmuls that
every CPU family fills — AVX2, AVX512, NEON, RVV, LASX. **WebAssembly leaves it empty**, which is why the
slow fallback runs at all. The shipped build *bypasses* the empty slot. Filling it instead, so that
`MlasIsQNBitGemmAvailable` returns true and B is prepacked at load, was built and measured (that variant is
not published here). On Qwen2.5 1.5B, 32/32 tokens correct either way:

| | Hook (shipped) | MLAS dispatch |
|---|---|---|
| Decode, 1 thread | **4.94 tok/s** | 4.23 |
| Decode, 6 threads | **19.16 tok/s** | 17.50 |
| One decode step | **232 ms** | 265 ms |
| WASM heap after load | **1,153 MB** | 1,448 MB |

About 9% slower and **+295 MB**, because prepacking keeps a second copy of B. On the 3B that overhead
scales to roughly +1.3 GB on top of 2.2 GB and would not fit at all.

The reason it matters is upgrades: an MLAS dispatch is the shape upstream would merge, and if stock
onnxruntime-web ever gets one, `custom/` can be deleted entirely.

## Long conversations, and trimming the KV cache

`createEngine` takes `autoTrim`, and the engine exposes `trimKV({ sink, recent })`. It keeps `sink` entries
from the front and `recent` from the back, dropping the middle:

```js
const eng = await createEngine(ort, tok, {
  model, data, ep: 'wasm', numLayers: 28,
  maxContext: 4096,       // hard ceiling; past it, step() throws rather than dying mid-reply
  autoTrim: true,         // trim instead of throwing
  sinkTokens: 32,         // kept from the front
  recentTokens: 3072,     // kept from the back
  trimAt: 3686,           // trim when the cache reaches this
});
await eng.trimKV();       // or drive it yourself
eng.cacheLen;             // entries actually held
eng.kvMB;                 // what that costs, for this model's layer count
```

Keeping a few tokens from the very start is not superstition: transformers park a large share of attention
on the first few positions regardless of content, and dropping them destabilises the distribution far more
than removing an equivalent slice from the middle. Here they are also the system prompt.

**This is not just slicing an array, and the obvious approach crashes.** The export bakes RoPE into K
*before* the cache, and slices the rotary table to exactly the current sequence length. So `position_ids`
must stay dense in `[0, cacheLen + n)` — continuing to count absolute positions after a trim is an
out-of-bounds Gather and ORT throws `indices element out of data bounds`. Positions must therefore be
renumbered, which leaves the retained keys carrying the phase of where they used to be, so `trimKV`
re-rotates them. RoPE rotations compose, so one constant-angle rotation moves the whole window exactly.
Measured behaviour and the verification against the model's own rotary table are in FINDINGS.md section 6b.

The crash itself is specific to exports that take `position_ids`, which here is only Qwen2.5 1.5B (and
Qwen3 1.7B, which declares both). The other seven are `GroupQueryAttention` exports that take
`input_ids` and `attention_mask` alone and derive position from the mask and the cache length internally,
so renumbering happens by construction and there is no rotary Gather to run off the end. **The
re-rotation is still required on all of them** -- the retained keys carry stale phase either way, and
nothing throws if you skip it. Do not read "GQA export" as "trimming is free there".

Consequences for you:

- **fp32 KV only.** Re-rotation on a float16 cache would need conversion; `trimKV` throws instead of
  silently doing the wrong thing.
- **Trimming loses what was trimmed.** It degrades by forgetting, not by degenerating: after repeated
  trims, output stays fully fluent (distinct 4-gram ratio 1.000). If a fact must survive, keep it in the
  sink or restate it.
**Which models can trim, and why the rest cannot.** `bench/kv_trim_all.sh` runs the whole suite --
re-rotation against a fresh prefill, a no-op trim, a real trim, recall with a no-trim control, and fluency
after repeated trims -- on every converted model. Six pass; three refuse, and the three reasons are not
the same kind of thing:

| Model | Layers | KV heads x head dim | RoPE | Re-rotation vs fresh prefill |
|---|---|---|---|---|
| Qwen2.5 1.5B | 28 | 2 x 128 | default, 1e6 | 9.6e-8 |
| Qwen3 1.7B | 28 | 8 x 128 | default, 1e6 | 1.0e-7 |
| Llama 3.2 1B | 16 | 8 x 64 | `llama3` rescaled | 1.4e-6 |
| Llama 3.2 3B | 28 | 8 x 128 | `llama3` rescaled | 1.2e-6 |
| Gemma 3 270M | 18 | 1 x 256 | per-layer-type, 1e6 / 1e4 | 5.8e-7 |
| Gemma 3 1B | 26 | 1 x 256 | per-layer-type, 1e6 / 1e4 | 1.2e-6 |

All six held a no-op trim exactly, renumbered and continued generating after a real trim, and stayed
fluent after repeated trims (distinct 4-gram ratio 1.000, except Llama 3.2 1B at 0.984). Recall after a
trim varies with whether the fact survived in the sink, which is why the suite runs a no-trim control.

| Refused | Reason | What kind of limit |
|---|---|---|
| Qwen3.5 0.8B | `past_recurrent.N` is `[1, 16, 128, 128]` -- a Gated DeltaNet accumulator with **no sequence axis**. There is no middle to drop, and trimming only the attention layers would leave 18 of 24 layers still carrying the influence of tokens at positions that no longer exist. | **Architectural.** Not fixable by better code. |
| Aion 2.3B | `rope_type: "yarn"`. `ropeTables` implements the `default` and `llama3` schedules and refuses anything else rather than approximating it. | **Unimplemented.** YaRN's schedule is deterministic, so this one could be added. |
| LFM3 1.7B | `partial_rotary_factor: 0.5` on its full-attention layers: only half of each head is rotated, so the split-half pairing the re-rotation assumes is wrong for it. | **Unimplemented.** Same as above. |

The refusals are refusals and not approximations for one reason: **a wrong rotation does not fail.** It
returns plausible-looking keys that are quietly scrambled, so the error surfaces as a model that has
subtly lost the plot rather than as an exception. `bench/kv_trim.mjs` carries a negative control for
exactly this -- Gemma 3 270M with its sliding base deliberately set wrong scores 0.42 instead of 5.8e-7.

Worth knowing: LFM3 is a hybrid but its state is *not* the blocker. `past_conv.N` is `[1, 6, 2048]`
(`conv_L_cache: 7`) -- six recent activations of a position-agnostic short convolution, every one of which
survives any sane trim. If the partial-rotary case were implemented, LFM3 would trim.

## Two size limits that will surprise you

Both were found by running the 3B, and neither is about the 4 GiB heap.

**Node cannot `readFileSync` a file over 2 GiB** (`ERR_FS_FILE_TOO_LARGE`). The 3B weights are 2.296 GB.
onnxruntime-web accepts a *path* for external data and streams it, so pass the path above that size:

```js
const size = fs.statSync(dataPath).size;
const data = size < 2 ** 31 ? new Uint8Array(fs.readFileSync(dataPath)) : dataPath;
```

**Chromium fails a single `fetch` of that size.** Not the server: `curl` pulls the same 2,296,365,056 bytes
in 0.52 s, and small files from the same directory load fine in the same page.

```
fetch('/model-3b/model.onnx')       -> 200, 251,269 bytes
fetch('/model-3b/tokenizer.json')   -> 200, 11,421,896 bytes
fetch('/model-3b/model.onnx_data')  -> FAILED: Failed to fetch
```

**Both are fixed**, and the second one was mis-diagnosed at first. `tools/shard_external.py` splits the
external data into ~1 GB files and writes a `model.json` manifest the worker reads. That made the CPU path
work — but WebGPU still failed, on the *smallest* shard, after the two larger ones had succeeded:

```
blob model.onnx_data.0   952 MB   ok
blob model.onnx_data.1   904 MB   ok
blob model.onnx_data.2   334 MB   FAILED
```

So it was never a per-file limit: Blobs accumulate against a **storage quota**, and only the WebGPU path
was requesting them as Blobs. Since the Blob buys nothing measurable anyway, the worker now always takes
`arrayBuffer()`. With both changes the 3B loads on both paths: 2,226 MB heap at 12.4 tok/s on CPU, or
**16 MB heap at 22.5 tok/s** on WebGPU.

If you host a model whose weights exceed ~2 GB, shard them:

```sh
python3 tools/shard_external.py model-3b            # -> model.onnx_data.{0,1,2} + model.json
```

and serve `model.json` alongside. `src/engine.mjs` takes either a single `data` value or an array of
`{path, data}` entries, so nothing else changes.

## What is done and what is not

**Measured and working:**

- WASM CPU 0.20 -> 20.8 tok/s (1.5B) and 11.4 tok/s (3B), with a flat heap on both.
- WebGPU 25.5 tok/s, 23 MB heap, on a real Apple `metal-3` adapter.
- The kernel does not move the output distribution: argmax agreement 1.0000 over 5,013,888 logits against
  stock ORT; top-1 1.0000 and mean KL 7.9e-5 against an exact fp32 reference.
- No leak on either path: 1,356 tokens over 16 turns at constant context, 0 MB drift.
- The kernel generalises to other architectures' shapes (Llama / Mistral / Phi dimensions, block 32–256,
  4 and 8 bit, with and without zero points).
- KV trimming with position renumbering and re-rotation, on all six models whose RoPE the re-rotation
  reproduces -- 16 to 28 layers, 1 to 8 KV heads, head dim 64 to 256 -- staying fluent after repeated
  trims. The other three refuse, for three different reasons.
- An MLAS WASM QNBit dispatch, built and measured slower here (not published).

**Deliberately not done:**

- *MLAS as the default* — 9% slower and +295 MB.
- *Relaxed SIMD* — measured at 12–16%, not enabled: it renames the artifact out from under the swap, or
  silently breaks older browsers. FINDINGS.md section 5.
- *q4f16* — converts correctly but is garbage on WebGPU (an upstream bug, reproduced on the **stock**
  export) and slower than fp32 on CPU. FINDINGS.md section 7.
- *A harder code sample for the model comparison* — the current one does not discriminate (92% top-1 for
  both models), so it cannot show whether the code-tuned 3B is actually better at code.

**Untested, and the honest risks:**

| | Status |
|---|---|
| Mobile browsers | Never tried. 1.15 GB of heap is the obvious risk; 2.2 GB for the 3B more so. |
| Models larger than 3B | Never tried. The 7B figure here is arithmetic. |
| Non-Apple GPUs | Only an Apple `metal-3` adapter was used. |
| Browsers with WebGPU but no JSPI | Could not construct one to test the fallback rationale. |
| 3B quality beyond 3 passages | Cross-entropy measured on three short texts, not a benchmark. |
| Context beyond ~1,475 tokens | Longest measured run. The 4,096 cap is a budget, not a tested limit. |
| Conversations beyond 20 turns | Longest measured run. |

## Keeping the patch alive across onnxruntime upgrades

The C++ is in real files, not embedded in a script:

```
custom/matmul_nbits_wasm_simd.h         the kernel -- header-only, no ORT dependencies
custom/matmul_nbits_wasm_hook.inc       the fast path spliced into ComputeBUnpacked<float>
custom/matmul_nbits_wasm_includes.inc   the includes
custom/ort-v1.30.0-wasm-matmulnbits.patch   a git patch of the whole change
```

Two ways to carry it forward, and they complement each other:

```sh
# Anchor-based. Tolerates unrelated edits nearby; fails loudly if an anchor or identifier moves.
python3 custom/apply_patch.py /path/to/onnxruntime

# Exact. Tells you which hunks no longer fit, which is what you want when reviewing a new release.
git -C /path/to/onnxruntime apply --check custom/ort-v1.30.0-wasm-matmulnbits.patch

# Regenerate the patch after re-basing:
custom/make_patch.sh /path/to/onnxruntime
```

`custom/matmul_nbits_wasm_hook.inc` lists every identifier it borrows from the surrounding function, so a
review against a new release is a matter of checking that list. The `.github/workflows/kernel.yml` CI job
re-applies the patch to a fresh checkout on every push, so drift shows up without a build.

The first thing to check on a new ORT release is whether WASM finally got an MLAS QNBit dispatch — grep
`platform.cpp` for `QNBitGemmDispatch`. If it did, drop this patch entirely.

## Build it yourself

```sh
custom/build_ort_wasm.sh custom     # ~20 min at --parallel 6 on an 8-core M1 Pro, 16 GB
custom/install.sh vendor/ort-custom # swaps the pair in node_modules, keeps .npm backups
custom/install.sh restore           # undo
```

Or skip it: `vendor/ort-custom/` is committed, and `.github/workflows/ort-wasm-build.yml` rebuilds on
demand. Requirements and the CI differences are in CUSTOM_BUILD.md.
