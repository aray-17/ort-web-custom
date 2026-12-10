# Findings: small language models in the browser on onnxruntime-web 1.30.0

All numbers below were measured, not estimated. Sections 1 to 8 are the Qwen2.5 work that built the
WASM CPU path; section 9 extends it to Qwen3 and Qwen3.5, and section 10 to Llama 3.2, Gemma 3, LFM3 and
Aion.

Two machines appear in this document:

- **Sandbox** (sections 1, 2, 4, 8): 1 vCPU, 4 GB RAM, no GPU. WebGPU ran on Chromium's software adapter
  (Dawn on SwiftShader), so those WebGPU results validate correctness only.
- **M1 Pro** (sections 3, 5, 6, 7): Apple M1 Pro, 8 cores (6 performance + 2 efficiency), 16 GB, macOS 26.6,
  Chromium 1243 via Playwright, real Apple `metal-3` adapter with `shader-f16`. Every number in sections 5
  and 6, and the real-GPU column in section 3, comes from this machine.

## 1. The published q4 model does not fit, for a reason unrelated to ORT-web

Source: `onnx-community/Qwen2.5-1.5B-Instruct`, `onnx/model_q4.onnx` (1,787,566,590 bytes).

- Only the 196 layer projections are 4-bit `MatMulNBits` (4 bits, block 32).
- `model.embed_tokens.weight` is plain fp32: 151936 x 1536, 933 MB, more than half the file.
- The model uses tied embeddings. The export expresses the lm_head as `Transpose(embed_tokens.weight) -> MatMul`.
  ORT constant-folds that Transpose at session init, creating a second fp32 copy of 933 MB.
- Rough heap budget in a 4 GB wasm32 address space: model bytes 1.79 GB + initializers ~1.8 GB + folded
  transpose 0.93 GB. That exceeds 4 GB before the first token.
- Native onnxruntime (CPU EP) on the same file is OOM-killed on a 4 GB machine. This is a model packaging
  problem first, a WASM problem second.

## 2. The fix: one shared 8-bit tensor for embedding and lm_head

`tools/convert.py` rewrites the graph:

- Embedding `Gather` becomes `com.microsoft.GatherBlockQuantized` (8-bit, block 32, reading the tensor as [V, 48, 32]).
- lm_head `MatMul` becomes `com.microsoft.MatMulNBits` (8-bit, block 32, `accuracy_level=4`) over the same bytes.
- Weights are written as external data.

Both ops accept the identical byte layout, so one 233 MB tensor serves both ends. Quality was measured with
`tools/verify.py` against an exact fp32 reference (teacher-forced on a 32-token greedy continuation):

| Variant | Size | Top-1 agreement | Mean KL | Greedy match |
|---|---|---|---|---|
| Original (reference) | 1.79 GB | 1.000 | 0 | 32/32 |
| 4-bit embedding, 4-bit lm_head | 1.15 GB | 0.938 | 0.0206 | 4/32 |
| 4-bit embedding, 8-bit lm_head | 1.26 GB | 0.969 | 0.0024 | |
| 8-bit both, separate tensors | 1.38 GB | 1.000 | 0.0001 | |
| **8-bit shared tensor, accuracy_level=4 (shipped)** | **1.15 GB** | **1.000** | **0.0002** | **32/32** |

The lm_head drives logits directly, so its precision matters most. Sharing the tensor makes 8-bit cost the
same as separate 4-bit tensors.

Native CPU (1 thread, 32 tokens): the shipped model takes 7.5 s with 1,469 MB peak RSS. Without
`accuracy_level=4` on the 8-bit lm_head it took 46.1 s with 2,067 MB peak RSS, because the CPU EP
dequantized the 151936-wide matrix on every step.

## 3. WebGPU: validated on software, then on real hardware

Real-GPU numbers (M1 Pro, Apple `metal-3`, `shader-f16` present, `maxBufferSize` 4,096 MB), which the
earlier SwiftShader run could not provide:

| Measurement | Result |
|---|---|
| Session create | 2.2 s (4.2 s including fetching the graph and weights) |
| WASM heap after load | **23 MB** |
| WASM heap after decoding | 69 to 82 MB, then flat |
| Decode speed | **25.5 tok/s** at ~90 context, 18.4 tok/s at ~750 |
| Greedy tokens vs native reference | **8/8** |
| 10-turn conversation | heap flat, slope 0.000 KB/token (section 6) |
| Chromium peak RSS | 2,797 MB, of which the GPU process is ~490 MB |

`shader-f16` is available here, so the q4f16 variant is testable on this machine (section 7).

The original software-adapter validation follows.


Full model through the workbench's module Worker and through a main-thread page, native WebGPU EP:

| Measurement | Result |
|---|---|
| Bundle | `ort.jspi.min.mjs` (native WebGPU EP, JSPI) |
| External data | passed as a `Blob` (a `Uint8Array` measures the same; see below) |
| Session create | 7.0 to 7.9 s |
| WASM heap after load | **23 MB** (weights went straight to the device) |
| WASM heap after decoding | 69 MB |
| Greedy tokens vs native reference | 4/4 on a main-thread page, 2/2 through the workbench Worker (`bench/headless.py`) |
| Step-0 logits vs exact fp32 reference | cosine 0.9998, identical top-5, max abs diff 0.46 |
| Chromium peak RSS | 4,177 MB (SwiftShader keeps "GPU" memory in system RAM) |

Op-level checks (micro-models, exact against numpy):

| Bundle | 4-bit Gather + MatMulNBits | 8-bit shared tensor |
|---|---|---|
| `ort.webgpu.min.mjs` (native EP, Asyncify) | pass | pass |
| `ort.jspi.min.mjs` (native EP, JSPI) | pass | pass |
| `ort.min.mjs` (legacy JSEP, what a plain browser import resolves to) | pass, but some nodes silently fall back to CPU | **session fails**: "Only 2b and 4b quantization is supported for MatMulNBits op" |
| `ort.wasm.min.mjs` (CPU) | pass | pass |

Takeaways:
- Use `ort.jspi.min.mjs` or `ort.webgpu.min.mjs`, not the default import. JSEP is deprecated and rejects 8-bit MatMulNBits.
- Pass external data as a `Blob` with the JSPI build if convenient, but **it is not what keeps the heap at
  23 MB**. Measured later on real hardware (section 5a): `ort.webgpu.min.mjs` handed a plain 1.07 GiB
  `Uint8Array` also reports a 23 MB baseline and an 82 MB peak. The WebGPU EP uploads the weights to the
  device and frees the staging either way. The 23 MB is because the weights leave the heap, not because of
  the Blob.
- Keep the KV cache on the GPU (`preferredOutputLocation: 'gpu-buffer'`) and dispose every replaced tensor. `src/engine.mjs` does both.
- SwiftShader exposes no `shader-f16`, so the q4f16 path was not tested here.

## 4. WASM CPU: correct but unusable, one missing kernel

Node, `onnxruntime-web` 1.30.0 WASM EP, 1 thread, same `.wasm` the browser loads:

| Measurement | Result |
|---|---|
| WASM heap after load | 1,142 MB (the original never gets here) |
| Greedy tokens vs native reference | 32/32 match |
| Decode speed | 0.20 tok/s |
| WASM heap after first decode step | 2,034 MB |

`bench/profile_wasm.mjs`, one decode step:

```
one decode step: 5248 ms
  MatMulNBits                      5193.7 ms  99.3%
  SimplifiedLayerNormalization        4.9 ms  0.1%
  ...
  lm_head alone: 980 ms
```

A 1536 x 8960 projection takes about 52 ms, roughly 0.26 GMAC/s. The WASM build has no MLAS quantized-GEMM
(`SQNBitGemm`) dispatch, so `MatMulNBits` takes the `ComputeBUnpacked` fallback: dequantize the whole weight
to fp32, then SGEMM, on every call. The fp32 scratch for the 151936 x 1536 lm_head explains the ~900 MB heap
jump. Setting `accuracy_level=4` changes nothing in WASM, while it gives a 6x speedup natively.

This matches upstream:
- microsoft/onnxruntime#28551 documents the fallback path (`MlasIsQNBitGemmAvailable` false leads to `ComputeBUnpacked`).
- microsoft/onnxruntime#23004 reports MatMulNBits at least 10x slower than DynamicQuantizeMatMul on CPU for 0.5B to 3B Qwen, Llama, Phi and Gemma.
- microsoft/onnxruntime#9191 added WASM SIMD only for the older int8 `qgemm` path (DynamicQuantizeMatMul, MatMulIntegerToFloat).

This is the gap behind heap exhaustion on the CPU path: without a packed 4-bit kernel, every step allocates
fp32 copies of weights.

### Rejected workaround: DynamicQuantizeMatMul

`DynamicQuantizeMatMul` has had a WASM SIMD kernel since microsoft/onnxruntime#9191, so rewriting the
layers to it would avoid the fallback. It quantizes activations per tensor, and Qwen2.5's activation
outliers break that. Measured natively (same MLAS math as WASM), teacher-forced against the exact reference:

| Variant (`tools/experiments/to_dqmm.py`) | Weights | Top-1 agreement | Mean KL |
|---|---|---|---|
| Shipped model (MatMulNBits) | 1.07 GiB | 1.000 | 0.0002 |
| All 197 matmuls to DynamicQuantizeMatMul | 1.72 GiB | 0.594 | 1.0161 |
| Same, but down_proj kept as MatMulNBits | 1.58 GiB | 0.844 | 0.0872 |

Outliers are not confined to down_proj. Making this work would need SmoothQuant-style calibration,
so the kernel route is the fix.

## 5. The custom build: the WASM CPU path becomes usable

`custom/build_ort_wasm.sh custom` builds onnxruntime-web's CPU artifact from v1.30.0 source with a WASM
SIMD `MatMulNBits` kernel hooked into `ComputeBUnpacked<float>`. On the M1 Pro the whole build took about
20 minutes at `--parallel 6`, and produced a 14.9 MB `ort-wasm-simd-threaded.wasm`.

Everything in CUSTOM_BUILD.md's pass table is met or beaten:

| Metric | Stock 1.30.0 | Target | **Custom build** |
|---|---|---|---|
| Greedy tokens vs `refs/reference.json` | 8/8 | same | **8/8** |
| Decode, Node, 1 thread | 0.20 tok/s | at least 2 | **5.39 tok/s** (27x) |
| One decode step (`bench/profile_wasm.mjs`) | 5,248 ms | under 500 | **230 ms** (23x) |
| `MatMulNBits` share of that step | 5,193.7 ms (99.3%) | | **203.3 ms** (91.5%) |
| lm_head alone | 980 ms | | **30 ms** (33x) |
| WASM heap growth on first decode step | about +890 MB | under 50 MB | **0 MB** |
| Heap across a conversation | not measured | flat after load | **flat** (section 6) |
| Kernel log line | absent | present | **present** |

The per-call fp32 dequantization buffer is gone, so the heap no longer moves when decoding starts: 1,153 MB
after load and 1,153 MB after the first step, against 1,142 MB then 2,034 MB for stock.

### Thread scaling (Node, `THREADS=n bench/node_run.mjs model exact`)

| Threads | 1 | 2 | 4 | **6** | 8 |
|---|---|---|---|---|---|
| tok/s | 5.39 | 10.28 | 17.46 | **20.76** | 18.59 |
| Heap | 1,153 MB | 1,153 | 1,153 | 1,154 | 1,154 |

32 greedy tokens also match the native reference exactly (`N=32 bench/node_run.mjs model exact`).

Scaling is near-linear to 4 threads and peaks at 6. Eight is *slower* than six: the M1 Pro has 6 performance
and 2 efficiency cores, and the kernel splits a matmul into column tasks that must all finish before the
next op, so a task landing on an efficiency core holds up the whole split. `workbench/worker.mjs` therefore
defaults to `hardwareConcurrency - 2` rather than `- 1`.

At 6 threads the WASM CPU path reaches the same speed as WebGPU on this machine.

### The kernel in isolation (`custom/kernel_test.mjs`, 1 thread)

| Shape | ORT fallback | Custom kernel | Speedup |
|---|---|---|---|
| down_proj, 1536 x 8960, 4-bit | 52 ms | 2.00 ms | 26x |
| gate_proj / up_proj, 8960 x 1536, 4-bit | 50 ms | 2.02 ms | 25x |
| q_proj / o_proj, 1536 x 1536, 4-bit | | 0.34 ms | |
| lm_head, 151936 x 1536, 8-bit | 980 ms | 30.49 ms | 32x |
| down_proj prefill, M=40 | | 54.87 ms | |

Summing those over the graph predicts a 222 ms decode step; the measured step is 223 ms.

Correctness is checked against a float64 reference written from the operator spec rather than from the
kernel, so a shared misreading of the layout cannot make both sides agree. Small shapes are checked
exhaustively, production shapes on 400 random plus all edge columns. Relative error is 1e-7 throughout, for
4-bit and 8-bit, with and without zero points, at block sizes 16, 32, 64 and 128.

### 5a. Which bundle to ship, measured

`ort.jspi.min.mjs` and `ort.webgpu.min.mjs` both drive the native WebGPU EP; they differ in how they
suspend (JSPI versus an Asyncify transform). Run head to head on the same model, same GPU, 5 turns with
context reset:

| | `ort.jspi.min.mjs` | `ort.webgpu.min.mjs` |
|---|---|---|
| Reference check | 8/8 | 8/8 |
| WASM heap, baseline / peak | 23 MB / 82 MB | 23 MB / 82 MB |
| Decode | 26.59 tok/s | 26.39 tok/s |
| Chromium peak RSS | 3,246 MB | 3,341 MB |
| **`.wasm` the user downloads** | **16.0 MB** | **25.5 MB** |

Identical on every axis that matters except size: the Asyncify transform costs 9.5 MB of download. So JSPI
is the better default, on download size rather than on memory.

For completeness, the artifacts: `ort-wasm-simd-threaded.wasm` 14.4 MB stock / 15.1 MB custom,
`.jspi.wasm` 16.0 MB, `.asyncify.wasm` 25.5 MB, `.jsep.wasm` 27.0 MB.

**Not verified:** whether browsers exist that have WebGPU but lack JSPI, which is the only reason to keep
the asyncify bundle as a fallback. The V8 flags for disabling JSPI had no effect on the Chromium used here
(`WebAssembly.Suspending` stayed defined), so no JSPI-less environment could be produced to test against.
That recommendation rests on the mechanism -- Asyncify is a compile-time transform, JSPI is a browser
feature -- not on a measurement.

### 5b. The MLAS dispatch: implemented, and measurably worse here

The upstream-shaped alternative to the hook is a real `MLAS_QNBIT_GEMM_DISPATCH` for WebAssembly, so that
`MlasIsQNBitGemmAvailable` returns true, B is prepacked once at `PrePack`, and 4-bit matmuls take
`ComputeBPacked` as they do on AVX2 or NEON. That variant was built and measured (it is not published in
this repository). Same model and machine, 32 greedy tokens:

| | Hook (shipped) | MLAS dispatch |
|---|---|---|
| Tokens vs reference | 32/32 | 32/32 |
| Decode, 1 thread | **4.94 tok/s** | 4.23 tok/s |
| Decode, 6 threads | **19.16 tok/s** | 17.50 tok/s |
| One decode step | **232 ms** | 265 ms |
| `MatMulNBits` within it | **205.1 ms** | 238.7 ms |
| WASM heap after load | **1,153 MB** | 1,448 MB |

So the upstream-shaped route is about 9% slower and costs **295 MB more heap**, because prepacking keeps a
second copy of B. The shipped runtime uses the hook. MLAS genuinely has no WebAssembly entry, so the gap is
structural rather than a quirk of this repository.

### Quality: does the kernel change the output distribution?

Greedy-token matching is a weak gate. The argmax survives a badly degraded distribution, and it probes one
path through one prompt: section 4's rejected `DynamicQuantizeMatMul` rewrite still produced fluent-looking
text while top-1 agreement fell to 0.594 and mean KL rose to 1.02. So the kernel is scored on the
distribution, two ways, because they fail differently.

**Against the stock artifact** (`bench/logits_diff.mjs`), same model, same inputs, one teacher-forced pass.
Both sides are fp32 and differ only in summation order, so quantization error and prompt choice cancel out
and only the kernel is under test:

| | |
|---|---|
| Logits compared | 33 positions x 151,936 vocab = **5,013,888 values** |
| Argmax agreement | **1.0000** (33/33) |
| Max absolute difference | **6.7e-5** on logits of magnitude ~17 |
| Mean absolute difference | 6.4e-6 |
| Max relative difference | 3.1e-6 against each position's peak logit |

**Against the exact fp32 reference** (`bench/quality.mjs`, scored off `tools/verify.py --dump-ref`), which
measures model quantization and kernel together and is comparable to the section 2 table:

| Variant | Top-1 agreement | Mean KL |
|---|---|---|
| Shipped model, native CPU (section 2) | 1.000 | 0.0002 |
| **Shipped model, custom WASM kernel** | **1.0000** | **7.96e-5** |
| Rejected: DynamicQuantizeMatMul (section 4) | 0.594 | 1.0161 |

**Threading does not perturb it.** At 6 threads the KL is identical to 1 thread (7.9637e-5, the same value),
and two runs are byte-for-byte identical. That is by construction rather than luck: each task owns a
disjoint range of output columns, so no two threads write the same output and each column's accumulation
order is fixed regardless of thread count.

**Free-running generation agrees exactly.** Teacher forcing cannot show error compounding across steps, so
stock and custom were also run as a 64-token greedy generation from the same prompt. Both stop on EOS after
47 tokens with byte-identical text. Longer multi-turn generations are coherent, on topic and terminate
normally, with no repetition loop or degeneration.

So the kernel is not a quality risk: it reproduces ORT's own dequantize-then-SGEMM result to within float32
accumulation noise. Any quality concern about this model belongs to the quantization in `tools/convert.py`,
which section 2 measures separately, not to the kernel.

### Relaxed SIMD: measured, deliberately not enabled

The kernel header compiles its multiply-add through `wasm_f32x4_relaxed_madd` when built with
`-mrelaxed-simd`, and through a plain multiply plus add otherwise, so the source supports both. Measured
side by side in `custom/kernel_test.mjs` on the M1 Pro:

| Shape | Baseline SIMD | Relaxed SIMD | Gain |
|---|---|---|---|
| down_proj | 1.97 ms | 1.73 ms | 12% |
| gate_proj / up_proj | 1.97 ms | 1.73 ms | 12% |
| lm_head (8-bit) | 30.43 ms | 25.66 ms | 16% |
| down_proj prefill, M=40 | 55.04 ms | 50.73 ms | 8% |

About 14% on a decode step, with no change in accuracy. The shipped artifact does **not** enable it:

- ORT's `--enable_wasm_relaxed_simd` renames the output to `ort-wasm-relaxedsimd-threaded.*`. No npm bundle
  requests that name, so `custom/install.sh` would copy a file nothing loads and the swap would silently
  stop taking effect.
- Forcing `-mrelaxed-simd` onto only `matmul_nbits.cc` keeps the filename but produces an artifact that
  fails to instantiate on browsers without relaxed SIMD, while still being named as the baseline build.
  The WASM CPU path is the fallback for machines that lack WebGPU, which skew older, so that trades
  reliability for 14%.

Enable it by passing `-mrelaxed-simd` if you control the browsers you target; the header needs no change.

### One build flag that is not optional

Build with `--enable_wasm_api_exception_catching`, **not** `--disable_wasm_exception_catching`. Exception
*throwing* is linked in either way (`onnxruntime_webassembly.cmake` passes `-s DISABLE_EXCEPTION_THROWING=0`),
but the `try`/`catch` at the ORT C API boundary is compiled into `api.cc` and `onnxruntime_c_api.cc` only
under the API flag. Without it an `ORT_ENFORCE`/`ORT_THROW` that reaches `OrtRun` or `OrtCreateSession`
unwinds past the boundary and aborts the module, so the session dies with a bare `Aborted()` instead of an
error string, and the artifact no longer behaves like the npm one it replaces. v1.30.0's own Release web CI
passes the API flag. Checked on the shipped artifact, feeding a malformed model:

```
npm stock artifact:  Can't create a session. ERROR_CODE: 7, ERROR_MESSAGE: Failed to load model ...
custom artifact:     Can't create a session. ERROR_CODE: 7, ERROR_MESSAGE: Failed to load model ...
```

Also do not add `--enable_wasm_relaxed_simd`: it renames the output to `ort-wasm-relaxedsimd-threaded.*`,
which no npm bundle requests, so the install swap would silently stop having any effect.

### Two things worth knowing before repeating this

**The kernel can be installed and still never run.** Each npm bundle loads a differently-named artifact:
`ort.wasm.min.mjs` and `ort.node.min.mjs` load `ort-wasm-simd-threaded.{mjs,wasm}` (the pair
`custom/install.sh` swaps), while `ort.jspi.min.mjs` loads `*.jspi.*` and `ort.min.mjs` loads `*.jsep.*`.
The WASM CPU EP runs perfectly well inside the JSPI artifact, so selecting EP `wasm` with the default JSPI
bundle reports success while executing entirely stock code. `workbench/worker.mjs` now refuses that
combination, and `bench/kernel_active.mjs` asserts the kernel's activation log actually appears. The
filename is a hardcoded literal in the bundle, so `numThreads = 1` does *not* change which artifact loads.

**ORT's log bypasses `console`.** The kernel announces itself with `LOGS_DEFAULT(WARNING)`, which the WASM
module writes straight to the process file descriptors. Hooking `console.warn` in Node sees nothing, so
`bench/kernel_active.mjs` runs the session in a child process and greps its combined output, the same
reason `bench/profile_wasm.mjs` forks.

### Two risks that were checked and did not materialise

- **Zero points.** ORT's own `MatMulNBitsQuantizer` defaults to `is_symmetric=False`, which emits a
  `zero_points` input; the original hook required `zero_points == nullptr` and would have skipped every
  such node. Scanning the real `model_q4.onnx` node table shows all 196 `MatMulNBits` nodes have exactly
  three inputs, so this export is symmetric and the guard was never hit. The kernel now handles packed
  uint8 zero points anyway, at both 4 and 8 bits, so an asymmetric export will not silently fall back.
- **Fusions.** v1.30.0 has `MatMulNBitsMlpFusion` and `MatMulNBitsQkvFusion`, which would route the largest
  matmuls into fused ops the hook never sees. Both are gated on a WebGPU kernel existing and are registered
  only for the WebGPU EP, and there is no CPU kernel for `MatMulNBitsMlp`, so on the WASM CPU path all 196
  nodes stay as `MatMulNBits`.

## 6. Reliability over a long conversation

`bench/reliability.py` drives the real workbench through N turns, samples the WASM heap after every token,
and reports whether the heap settles. This is the test that distinguishes "it runs" from "it keeps running".

Interpreting the heap needs one fact: **a `WebAssembly.Memory` can only grow.** The reported figure is a
high-water mark, never live usage, so it legitimately steps up as the KV cache grows (56 KB per token of
context) and never comes back down. A least-squares slope over the whole run cannot tell one bounded step
apart from a genuine leak. So the harness has two modes, and the second is the decisive one:

| Run | Turns | Tokens | Context | Heap | Verdict |
|---|---|---|---|---|---|
| WebGPU, growing context | 10 | 532 | 746 | 23 MB load, 69 MB after first decode, then flat | flat |
| WebGPU, context reset each turn | 16 | 1,356 | held low | 23 MB load, 82 MB, **0 MB drift** | **no leak** |
| WASM CPU, growing context | 20 | 1,079 | 1,475 | 1,154 -> 1,360 MB in two steps | tracks context |
| WASM CPU, context reset each turn | 16 | 1,356 | held low | **1,154 MB, 0 MB drift, 0 slope** | **no leak** |

With context reset between turns nothing justifies growth, so any rise would be a leak. Both paths hold
exactly flat across 1,356 generated tokens. In the growing-context run the WASM heap rises 206 MB while
context goes 88 -> 1,475; the KV cache alone accounts for ~152 MB of that, the remaining ~54 MB being
allocator chunking. Growth tracks context, not turns or tokens.

### Speed against context

Decode slows as context grows, on both paths, which is ordinary O(context) attention rather than a defect:

| Context | ~90 | ~300 | ~750 | ~1,475 |
|---|---|---|---|---|
| WebGPU | 25.5 tok/s | 23.4 | 18.4 | |
| WASM CPU, 6 threads | 22.6 | 19.9 | 16.9 | 12.6 |

### Memory budget

wasm32 caps the address space at 4 GiB.

| Path | After load | At 1,475 context | Headroom |
|---|---|---|---|
| WebGPU (JSPI, Blob) | 23 MB | 82 MB | essentially the whole 4 GiB |
| WASM CPU (custom) | 1,154 MB | 1,360 MB | about 2.6 GiB |

On WebGPU the weights and KV live on the device, so the WASM heap stays tiny; the cost moves to GPU memory,
which on an integrated GPU comes out of system RAM. Chromium's peak RSS was about 2.8 GB on the WebGPU runs
(GPU process ~490 MB) and 4.3 to 5.2 GB on the WASM CPU runs.

`src/engine.mjs` now enforces a context ceiling (`DEFAULT_MAX_CONTEXT`, 4,096 tokens = 224 MB of KV) and
throws a legible error instead of letting an unbounded cache exhaust the address space mid-reply. Qwen2.5
allows 32,768 tokens, which would need 1.8 GB of KV on top of 1.15 GB of weights and does not fit.

## 6b. KV-cache trimming for long conversations

`src/engine.mjs` can now drop the middle of the KV cache instead of refusing to continue past
`maxContext`: `trimKV({ sink, recent })` keeps `sink` entries from the front and `recent` from the back,
and `autoTrim: true` calls it automatically at a threshold.

Two things about this export make it less simple than slicing an array, and both were found by running it:

**Positions must be renumbered, not continued.** The export slices the rotary cos/sin table to the current
sequence length, so `position_ids` must stay below `cacheLen + n`. Continuing to count absolute positions
after a trim fails immediately:

```
Non-zero status code returned while running Gather node '/model/layers.0/self_attn/Gather_4'
indices element out of data bounds, idx=320 must be within the inclusive range [-289,288]
```

So `pos` and `cacheLen` are now tracked separately: `position_ids` follows the renumbered cache, and
`attention_mask` is sized to `cacheLen + n` rather than to the absolute position.

**The surviving keys must be re-rotated.** RoPE is baked into K *before* the cache -- the graph builds
`present.N.key` as `Concat(past, Add(Mul(k, cos), Mul(rotate_half(k), sin)))` with cos/sin gathered by
`position_ids` -- so renumbering leaves the retained window carrying the phase of where it used to be.
Composing a second rotation fixes it exactly, because RoPE rotations compose:

    rotate(RoPE(k, p), theta*d) == RoPE(k, p + d)

The whole retained window shifts by the same amount, so the angle is constant and the cosines are computed
once per trim. Only K is rotated; V carries no position. Convention confirmed from the graph: split-half
at `head_dim/2 = 64`, `theta_i = rope_theta^(-2i/head_dim)` with `rope_theta = 1e6`.

That formula was checked against the model's own rotary table rather than assumed. It agrees to about
2e-6 at position 100 and 3.6e-5 at position 1000. The residual is not storage rounding: it grows with
position, which is the exporter computing `theta * p` in float32 and losing angle precision as the product
grows. At the context lengths in play the error is ~1e-5 on unit-magnitude cosines, which is negligible.

### Measured (1.5B, WASM CPU, 6 threads)

| Check | Result |
|---|---|
| No-op trim (window covers the cache) | 40 -> 40, dropped 0 |
| Real trim | 40 -> 20, positions renumbered, generation continues |
| Recall, **no trim** (control) | **recalls** the fact: "Your access code is 4471 and your project is called Lantern" |
| Recall, trimmed past the fact | forgets it, but answers coherently: "I don't have access to your specific information" |
| Fluency after repeated trims | distinct 4-gram ratio **1.000**, on topic, no repetition |
| Heap | flat at 1,262 MB across all runs |

The control arm matters: a 1.5B model sometimes fails recall with a *full* cache, so without it "the model
forgot" would be mistaken for "trimming broke it". Trimming degrades by losing what was trimmed, which is
the intended behaviour, rather than by degenerating.

### Every model, not just the one it was written against

`bench/kv_trim_all.sh` runs the whole suite on each converted model and writes one JSON line per model
(`bench/kv_trim.jsonl`). The shapes vary more than the 1.5B suggests -- 16 to 28 layers, 1 to 8 KV heads,
head dim 64 to 256 -- and the suite reads all of them off the session rather than from `config.json`,
because the session is what `trimKV` has to slice.

| Model | Layers | KV heads x head dim | No-op held | Generated after trim | Fluency |
|---|---|---|---|---|---|
| Qwen2.5 1.5B | 28 | 2 x 128 | yes | yes | 1.000 |
| Qwen3 1.7B | 28 | 8 x 128 | yes | yes | 1.000 |
| Llama 3.2 1B | 16 | 8 x 64 | yes | yes | 0.984 |
| Llama 3.2 3B | 28 | 8 x 128 | yes | yes | 1.000 |
| Gemma 3 270M | 18 | 1 x 256 | yes | yes | 1.000 |
| Gemma 3 1B | 26 | 1 x 256 | yes | yes | 1.000 |

Recall after a trim is the one result that does not generalise, and it should not be read as a pass/fail:
Qwen3 1.7B and Gemma 3 270M still answered correctly after trimming while the others did not, which
tracks how much of the planted fact fell inside the 32-token sink rather than anything about the
mechanism. What is uniform is that no model degenerated and every model kept generating after a trim.

One portability note, since it is the kind of thing that makes a cross-model suite quietly meaningless:
the suite's prompt is re-encoded with each model's own tokenizer rather than reused as token ids.
`refs/reference.json` holds Qwen ids, and feeding those to a 128k-vocabulary Llama is an out-of-bounds
Gather rather than a test. For Qwen the round-trip reproduces `prompt_ids` exactly, so the 1.5B numbers
above are unchanged by that.

`createEngine` also gained `dispose()`. Each session owns ~1.15 GB of weights inside a 4 GiB address space,
so holding two is tight and three reliably throws `std::bad_alloc` -- which is exactly how the first
version of the trim test died.

## 6c. Qwen2.5-Coder-3B: runs on both paths, after two browser size limits

`onnx-community/Qwen2.5-Coder-3B-Instruct` (36 layers, hidden 2048, intermediate 11008, 2 KV heads,
vocab 151936). Note `onnx-community/Qwen2.5-3B-Instruct` does not exist; several other 3B repos are gated.

### It is a different, much better export

Unlike the 1.5B q4 export, this one is onnxruntime-genai shaped:

| | Qwen2.5 1.5B q4 | Coder-3B q4 |
|---|---|---|
| Attention | ~1,100 decomposed ops | **`GroupQueryAttention`** |
| Norms | separate ops | `SkipSimplifiedLayerNormalization` |
| q/k/v | three matmuls | one fused `qkv_proj` |
| lm_head | `Transpose(embedding) -> MatMul`, folded to a 933 MB fp32 copy | **already `MatMulNBits`** with its own weights |
| `position_ids` input | required | **absent** -- GQA derives position internally |
| MatMulNBits nodes | 196 | 181 (36 x 5 + lm_head) |

So it is a cleaner export than the 1.5B's. Two consequences: `tools/convert.py`'s tied
rewrite does not apply (there is no Transpose to fold and nothing to tie), and the engine must not send
`position_ids` at all.

What it does still have is the same packaging fault: `model.embed_tokens.weight` is fp32 at **1,187 MB**,
over a third of the 2.97 GB of initializers. `tools/convert.py --embed-only` quantizes just that to 8-bit
`GatherBlockQuantized`, leaving the already-quantized lm_head alone: **2.97 GB -> 2.14 GB**.

### Measured on the WASM CPU path (custom kernel, 6 threads)

| | |
|---|---|
| Load | 5.2 s |
| WASM heap after load | **2,207 MB** |
| Heap after 8 turns | 2,401 MB, stepping twice then flat |
| Decode | **11.4 tok/s** at short context, 9.0 at ~770 |
| KV cache | 72 KB/token (36 layers), 54 MB at context 770 |
| Headroom against the 4 GiB cap | ~1.6 GB |
| Output | correct Python and Rust; recalls the first request correctly at turn 4 |

It fits, and comfortably. The MLAS variant (section 5b) would not: prepacking cost +295 MB on the 1.5B,
which scales to roughly +1.3 GB here, on top of 2.2 GB.

### Two limits found by running it

**Node cannot read the weights with `readFileSync`.** The external data is 2.296 GB and Node's
`readFileSync` caps at 2 GiB (`ERR_FS_FILE_TOO_LARGE`). onnxruntime-web accepts a *path* for external data
and streams it in that case, so pass the path rather than the bytes; `bench/run_model.mjs` picks whichever
applies based on the file size.

**Chromium refuses a single fetch of that size**, which currently blocks the 3B on WebGPU in the browser:

```
fetch('/model-3b/model.onnx')       -> 200, 251,269 bytes
fetch('/model-3b/tokenizer.json')   -> 200, 11,421,896 bytes
fetch('/model-3b/model.onnx_data')  -> FAILED: Failed to fetch
```

This is not the server: `curl` pulls the whole 2,296,365,056 bytes in 0.52 s, and the small files from the
same directory load fine in the same page. `serve.py` also does not advertise `Accept-Ranges`, so the
browser has no way to fetch it piecewise.

**Fixed, and the cause was not what it looked like.** `tools/shard_external.py` rewrites the external-data
references across several ~1 GB files and writes a `model.json` manifest for the worker to read. That alone
made the CPU path load in the browser (3.0 s, 12.4 tok/s) -- but WebGPU still failed, and the diagnostic
was informative:

```
blob model.onnx_data.0   952 MB   ok
blob model.onnx_data.1   904 MB   ok
blob model.onnx_data.2   334 MB   FAILED: Failed to fetch
```

The *smallest* shard failed, after ~1.86 GB had already succeeded. So the limit is not per-file at all: it
is a cumulative **Blob storage quota**, and only the WebGPU path was hitting it because only that path
fetched weights as Blobs. Section 5a had already shown the Blob buys nothing measurable, so the worker now
always takes `arrayBuffer()`. With sharding plus that change, both paths load:

| 3B in the browser | Load | WASM heap | Decode |
|---|---|---|---|
| WASM CPU | 3.0 s | 2,226 MB, flat at 2,333 | 12.4 tok/s |
| WebGPU (JSPI) | 2.5 s | **16 MB**, 60 MB peak | **22.5 tok/s** |

Chromium peak RSS on the WebGPU run was 3,794 MB with 927 MB in the GPU process. The 1.5B is unaffected by
the Blob change: still 8/8 with a 23 MB heap on WebGPU and 1,154 MB on the CPU path.

## 6d. Quality: Qwen2.5 1.5B against Qwen2.5 Coder 3B

Greedy-token matching cannot compare two different models -- there is no shared reference continuation.
Cross-entropy on the *same* held-out text can. `bench/compare_models.mjs` teacher-forces three passages
through both models in the runtime that will serve them:

| Passage | Qwen2.5 1.5B | Qwen2.5 Coder 3B |
|---|---|---|
| prose | 1.922 (ppl 6.8, top-1 54%) | **1.862** (ppl 6.4, top-1 47%) |
| code | 0.325 (ppl 1.4, top-1 92%) | **0.316** (ppl 1.4, top-1 92%) |
| technical | 4.464 (ppl 86.8, top-1 22%) | **4.180** (ppl 65.4, top-1 20%) |
| **mean CE** | 2.237 | **2.119** |

The 3B is better by 0.117 nats/token, about **12% lower perplexity** -- a modest gain for double the
weights and roughly half the CPU speed.

Three caveats, because this is three short passages and not a benchmark:

- **The code passage does not discriminate at all** (0.325 vs 0.316, both 92% top-1). A textbook binary
  search is too predictable to separate a code-tuned model from a general one; a harder sample would.
- **The 3B has *lower* top-1 on prose despite better cross-entropy** (47% vs 54%). Its distribution is
  better calibrated while its argmax disagrees more often, which matters if you decode greedily: a better
  CE does not automatically mean better greedy output.
- Both are scored after quantization, in the shipped runtime. That is the right comparison for deciding
  what to deploy, but it does not separate model quality from quantization loss.

## 7. q4f16: correct on CPU, garbage on WebGPU, and not worth shipping yet

`tools/convert.py --f16` applies the same tied 8-bit rewrite to `model_q4f16.onnx`, giving a 0.95 GB model
against 1.07 GiB for the fp32 build. The conversion is correct. The variant is still not usable, for two
independent reasons.

### It produces garbage on WebGPU, and so does the unmodified export

| Path | 8-token reference check |
|---|---|
| Native onnxruntime, Python, CPU | **8/8 correct** |
| WASM CPU EP, in the browser | **8/8 correct** |
| WebGPU, `ort.jspi.min.mjs` | **0/8** -- output is `Ex!!!!!!!` |
| WebGPU, `ort.webgpu.min.mjs` (asyncify) | **0/8** -- same |
| **Unmodified `model_q4f16.onnx`, WebGPU, JSPI** | **0/8** -- same |

The last row is what matters: the stock onnx-community export, with no rewrite of ours, fails identically.
So this is not the tied-tensor conversion, and not the bundle. The variable is the execution provider.
Every turn also runs to the token cap without ever emitting EOS, which is the usual second symptom.

This is the fp16 overflow class of bug tracked as microsoft/onnxruntime#26732, now reproduced on a real
Apple `metal-3` adapter rather than inferred.

The operators themselves are fine. `bench/op_check.py` runs micro-models on the real GPU and compares
against a numpy reference:

| Op | 4-bit fp32 | 4-bit fp16 | 8-bit fp32 | 8-bit fp16 |
|---|---|---|---|---|
| `MatMulNBits` | 7.4e-8 | 6.8e-4 | 1.3e-7 | 7.2e-4 |
| `GatherBlockQuantized` | 0 | 2.8e-4 | 0 | 3.7e-4 |

All pass (fp16 relative error of ~7e-4 is normal for the format). So the fault is in the fp16 graph as a
whole on WebGPU -- accumulated activations, attention, or the rotary path -- not in the quantized ops.

### On the CPU path it is slower than the fp32 model, not faster

The custom kernel hooks `MatMulNBits<float>::ComputeBUnpacked`. The f16 model instantiates
`MatMulNBits<MLFloat16>`, which the kernel does not cover, so those nodes take ORT's original dequantize-
then-GEMM fallback. Measured in the browser on the WASM CPU EP: **3.8 tok/s**, with the heap going from
1,141 MB to 2,158 MB on the first decode -- the ~1 GB per-call scratch is back. The fp32 model on the same
path does 20.8 tok/s with a flat 1,154 MB.

### Conclusion

q4f16 is currently broken where it would help (WebGPU) and unaccelerated where it works (CPU). The fp32
model remains the right choice on both paths. Reviving this needs either the upstream WebGPU fp16 bug
fixed, or an `MLFloat16` version of the kernel, and the second is only worth doing if the first lands.

Kept in the repo because the conversion is correct and the negative result is reproducible:
`python3 tools/convert.py --f16` then `python3 bench/reliability.py --ep webgpu --model-base ../model-f16`.

## 8. Other upstream items relevant to this model

- WebGPU fp16 overflow producing garbage on small LLMs (Gemma 3 270M): microsoft/onnxruntime#26732. Same risk class for q4f16 Qwen; not reproduced here.
- WebGPU Concat with 8+ inputs silently returns zeros (storage-buffer binding limit): microsoft/onnxruntime#32757.
- Safari JSEP runaway CPU and memory: microsoft/onnxruntime#26827.
- ORT 1.29 release notes: on-demand loading of Blob-backed external data (JSPI builds only), and WebGL/JSEP deprecation in favor of the native WebGPU EP.

## 9. Qwen3, Qwen3.5 and a 64-bit heap

Everything in this section was measured on the M1 Pro in Playwright's Chromium 153, 6 threads, greedy,
through the workbench worker (`bench/check_ref_browser.py --speed`). The one exception is the Node runs,
which say so.

### Which Qwen is "latest" for a browser

As of November 2026 the newest open-weight Qwen releases are 3.8 (August: 27B dense, and a 180B MoE) and 3.6
(April: 27B, 35B-A3B). At 4-bit those start around 14 GB. Qwen3.5 (February) is the newest family with
small sizes: 0.8B, 2B, 4B and 9B. So that is the target.

### How a check works

`bench/native_ref.py` plays a 4-turn conversation through the **original** onnx-community export on native
onnxruntime's CPU EP, feeding tokens in exactly the chunks the engine uses, and records every token.
`bench/check_ref.mjs` (Node) and `bench/check_ref_browser.py` (Chromium) then teacher-force the converted
model through that stream and score top-1 agreement at every generated position. Turn 1 plants a name and a
number, and turn 4 asks for both. A cache that does not survive a turn boundary (attention KV, or Qwen3.5's
conv and recurrent state) therefore collapses a whole turn rather than flipping one token.

### Results

| Model | Export layout | Converted | WASM agreement | Decode | Prefill (440 tok) | Heap |
|---|---|---|---|---|---|---|
| Qwen3.5 0.8B | Text, tied 4-bit embedding | 0.52 GiB | 114/114 | 27.0 tok/s | 107 tok/s | 682 MB |
| Qwen3.5 2B | VL: embed + decoder + vision | 1.24 GiB | 88/88 | 12.8 tok/s | 42 tok/s | 1,385 MB |
| Qwen3.5 4B | VL | 2.66 GiB | 94/94 | 4.2 tok/s | 10.6 tok/s | 2,985 MB |
| Qwen3.5 9B | genai fp16, no embedding | 5.41 GiB | 99/99 (memory64) | 2.2 tok/s | 5.1 tok/s | 5,756 MB |
| Qwen3 1.7B | like Qwen2.5 1.5B | 1.20 GiB | 83/84 | 12.0 tok/s | 33 tok/s | 1,344 MB (Node) |

The 2B, 4B and 9B rows were measured with conversion passes and a memory64 runtime that this repository
does not include (see "Qwen3.5 2B, 4B and 9B" below). Everything needed to reproduce the 0.8B and 1.7B rows
is here.

Decode is measured over 128 tokens after a 440-token prompt, so at a longer context than section 5's
short-prompt figures (the same harness gives Qwen2.5 1.5B 18.6 tok/s against section 5's 20.8). The table
gives the best isolated run. **The spread between runs was large**, and it tracked memory pressure, not the
code: once the 4B and 9B runs had pushed the machine about 6 GB into swap, every later run read low. The
attention-only models suffered most. All runs, in decode tok/s:

| Model | WASM runs | memory64 runs |
|---|---|---|
| Qwen3.5 0.8B | 27.0, 26.9 | 21.9, 22.3 |
| Qwen3.5 2B | 12.8, 10.5 (swapping), 12.8 | 10.4, 9.6 (swapping), 10.3 |
| Qwen3.5 4B | 4.1, 4.2 | 3.7 (2.8 with a concurrent Node job, discarded) |
| Qwen3.5 9B | | 2.2 (swapping) |
| Qwen3 1.7B | 7.1 (Spotlight indexing), 12.0, 7.6 (swapping), 9.5 (swapping) | |
| Qwen2.5 1.5B | 18.6, 10.3 (swapping), 12.6 (swapping) | |

Treat the speed column as what an unloaded M1 Pro does, and expect less on a busy machine.

The single Qwen3 miss is turn 3, token 7: " broken" over the reference's " beneath" by a logit margin of 0.029.
`tools/convert.py` requantizes the Qwen3 embedding and lm_head to 8-bit, exactly as for Qwen2.5, so near-ties
can flip. Qwen3.5 keeps the export's own 4-bit tensors, so it matches exactly.

### Qwen3.5 is a hybrid, and the engine reads that off the session

Three of every four Qwen3.5 layers are Gated DeltaNet linear attention. They take `past_conv.N` and
`past_recurrent.N` (the 9B export calls them `past_key_values.N.conv_state` / `.recurrent_state`), which are
fixed-size and zero-initialised, rather than a KV cache that grows per token. Every fourth layer is ordinary
attention. `src/engine.mjs` builds its cache from the session's own input names, shapes and dtypes, so one
engine serves all three families. Two consequences:

- Special tokens come from the tokenizer, not from Qwen2.5's ids. Qwen3.5's vocabulary is 248,320, and
  the old fixed `id < 151643` filter would have eaten real text.
- A hybrid context cannot be trimmed. The recurrent state is a running summary of every token, with
  nothing per-token to cut, so `trimKV()` throws and the workbench asks the user to clear the conversation.

### Qwen3.5 2B, 4B and 9B: measured, not published here

The larger Qwen3.5 exports do not run on onnxruntime-web as published, and getting them there took work
that is kept out of this repository:

- **2B and 4B** are vision-language bundles: a separate embedding graph, a decoder that takes
  `inputs_embeds` and three-axis mRoPE positions, and a vision encoder. They were rewritten into one
  text-only graph that stores the tied embedding once, in a layout both the CPU and WebGPU kernels accept.
  The native reference still runs the original two graphs (`bench/native_ref.py --embed`), and agreement
  is exact.
- **9B** exists only as an fp16 onnxruntime-genai export that does not load on onnxruntime 1.30 at all.
  It was converted to a 4-bit graph of 5.41 GiB. Its reference is native onnxruntime on the converted graph,
  because the fp16 original cannot run on a CPU EP, so 99/99 shows that the browser runs it exactly as
  native onnxruntime does, not how much quantization cost.
- **A 64-bit heap.** A wasm32 heap stops at 4 GiB, which the 9B does not fit. onnxruntime 1.30 no longer
  has a supported wasm64 build; a restored one was built and checked with a model's weights placed above
  4 GiB (94/94 on a 4B loaded behind another resident 4B, heap 5,629 MB). Its cost is decode speed, from the
  bounds check on every memory access that a 32-bit heap gets free from guard pages:

| | WASM (4 GiB) | memory64 | |
|---|---|---|---|
| Qwen3.5 0.8B decode | 27.0 tok/s | 22.3 tok/s | -17% |
| Qwen3.5 2B decode | 12.8 tok/s | 10.4 tok/s | -19% |
| Qwen3.5 4B decode | 4.2 tok/s | 3.7 tok/s | -12% |

### WebGPU

The same converted graphs, on the M1 Pro's GPU (JSPI bundle, KV cache on the GPU):

| Model | Agreement | Decode | Prefill (440 tok) | WASM heap |
|---|---|---|---|---|
| Qwen3.5 0.8B | 114/114 | 34.6 tok/s | 755 tok/s | 40 MB |
| Qwen3.5 2B | 88/88 | 17.7 tok/s | 27 tok/s | 58 MB |
| Qwen3.5 4B | 94/94 | 9.1 tok/s | 14 tok/s | 100 MB |
| Qwen3 1.7B | 83/84 (the same near-tie) | 29.1 tok/s | 276 tok/s | 51 MB |

The 2B and 4B prefill much more slowly than the 0.8B, and more slowly on WebGPU than on the CPU.

### The onnxruntime repository went missing

`github.com/microsoft/onnxruntime`, releases included, returned 404 from about 2026-11-18 until 2026-12-05.
npm's `onnxruntime-web@1.30.0` and PyPI's wheels were unaffected throughout, so running anything here was
never affected. Building the runtimes needs the source, so during the outage this repository carried it as a
submodule of a local mirror made from a clone taken before the outage.

Upstream is reachable again and the submodule points at it, at tag `v1.30.0` (commit `f2c39fe2`). The
mirror's `onnxruntime/` tree was `4d6fa476…`, identical to upstream's at that commit, which is how the
switch back was verified. `custom/build_ort_wasm.sh` refuses any source whose `onnxruntime/` tree is not
that one; `ORT_REPO` points it at any other clone.

The episode is the argument for checking a *subtree* rather than a commit or a root tree: the commit SHA
and root tree differed between upstream and every mirror, while `onnxruntime/` was identical in all of
them.


## 10. Beyond Qwen: Llama 3.2, Gemma 3, LFM3 and Aion

Six more models from four families, chosen as the small open models with published ONNX exports in
November 2026. Measured as in section 9: M1 Pro, Chromium 153 through the workbench worker, 6 threads,
greedy, `bench/check_ref_browser.py --speed`; Node runs say so.

### Results

| Model | Export | Conversion | Converted | Agreement | Decode | Prefill (~450 tok) | Heap |
|---|---|---|---|---|---|---|---|
| Gemma 3 270M | onnx-community q4 | `keep` | 0.26 GiB | 85/85 | 52.5 tok/s | 155 tok/s | 331 MB |
| Gemma 3 1B | onnx-community q4 | `keep` | 0.73 GiB | 84/84 | 23.8 tok/s | 59 tok/s | 835 MB |
| Llama 3.2 1B Instruct | onnx-community q4 | `tie8` | 0.90 GiB | 91/93 | 17.5 tok/s | 36 tok/s | 1,003 MB |
| LFM3 1.7B | onnx-community q4 | `keep` | 1.11 GiB | 133/135 | 16.4 tok/s | 42 tok/s | 1,199 MB |
| Aion 1.0 Instruct 2.3B | Microsoft's WebGPU (q4f16) | `fp32` | 1.34 GiB | 80/80 (fp32 reference) | 7.2 tok/s | 19 tok/s | 1,699 MB |
| Llama 3.2 3B Instruct | onnx-community q4 | `tie8`, 3 shards | 2.16 GiB | 97/97 | 6.4 tok/s | 14 tok/s | 2,384 MB |

Heap is after the 4-turn agreement check. Every model passes the check in Node and in Chromium with the
custom kernel active, and every chat format matches the model's own template (below). The speed prompt is
the one section 9 uses, wrapped in each model's own chat format; these models stop after 66 to 121 tokens
rather than running to 128. Two isolated runs each, decode then prefill, best in the table:

| Model | Run 1 | Run 2 |
|---|---|---|
| Gemma 3 270M | 52.5, 154.7 | 40.0, 138.2 |
| Gemma 3 1B | 23.8, 58.6 | 15.2, 35.2 |
| Llama 3.2 1B | 17.5, 36.3 | 12.9, 26.0 |
| LFM3 1.7B | 16.4, 41.9 | 9.6, 22.9 |
| Aion 2.3B | 7.2, 18.7 | 5.9, 14.8 |
| Llama 3.2 3B | 6.4, 14.4 | 4.7, 9.9 |

The second round ran with macOS's media analysis daemon and another app taking about 1.6 cores between
them (sampled just after) and 3.2 GB of swap in use, so it reads 20 to 40% low; as in section 9, treat the table as an unloaded
machine. The decode cost tracks weight bytes per token plus the lm_head: Aion's 200,029-row lm_head is 50
of the 317 ms of a single-thread decode step, and MatMulNBits is 98% of that step.

### What each export needed

- **Llama 3.2** ships the Qwen2.5 fault: an fp32 embedding (1,002 MB in the 1B, 1,503 MB in the 3B), tied
  to an lm_head written as `Transpose(embedding) -> MatMul`. `tie8` turns it into one shared 8-bit tensor:
  1.69 to 0.90 GiB, and 3.17 to 2.16 GiB for the 3B, which `tools/shard_external.py` then splits into three
  files under the browser's fetch limit.
- **Gemma 3** is already 4-bit throughout, but stores its tied embedding twice: once for the lookup
  (`GatherBlockQuantized` over [V, K/2]) and once for the lm_head (`MatMulNBits` over [V, K/32, 16]). The bytes
  are identical, so the lookup now reads the lm_head's copy in place, with the zero-point correction the
  converter uses for Qwen3.5's tie (`gather_in_matmul_layout`): 40 MB saved on the 270M, 72 MB on the 1B. Its 262,144-entry vocabulary has a cost
  the export does not avoid: there is no `num_logits_to_keep`, so a 440-token prefill also computes 440
  rows of logits (461 MB of fp32 on the 270M).
- **LFM3** is a hybrid: half its 24 layers are short convolutions carrying a `past_conv.N` state of
  [6, 2048], and the attention layers alternate between full and a 256-token sliding window. The engine
  needed nothing new for it: it treats any non-KV state input as fixed-size state, as for Qwen3.5. The
  converter trims its rotary tables from 262,144 rows to 32,768 (168 MB) and unfolds its tied lm_head
  Reshape (63 MB).
- **Aion** exists as ONNX only in an onnxruntime-genai WebGPU build that computes in fp16: fp16 scales,
  norms, rotary tables, KV cache and logits. The WASM kernel is fp32-only, so `fp32` widens every fp16
  initializer (303 of them), Cast and type annotation, and leaves the 4-bit weights alone. Two smaller
  surprises: its KV inputs leave the head size symbolic (`kv_cache_head_size`), which the engine and the
  reference now take from `config.json`, and that `config.json` says `model_type: qwen3`, which is why the
  engine recognises chat formats by their special tokens.

### Chat formats, and checking them

The engine feeds a conversation incrementally, so it cannot re-render a Jinja template each turn;
`chatFormat()` in `src/engine.mjs` writes each family's format out by hand (ChatML for Qwen and LFM3,
Llama 3's header blocks, Gemma's turns, Aion's control tokens). That is the part most likely to drift, so it
is checked twice:

- `bench/native_ref.py` renders the conversation with the model's own `chat_template` through jinja2 and
  compares it with the hand-written text. All six matched on every turn compared.
- `bench/check_ref.mjs` checks that `chatFormat()` reproduces the reference's prompt and turn-close chunks
  token for token, which also covers the JavaScript tokenizer. All eight models with a multi-turn
  reference match (Qwen2.5 1.5B's reference predates the format, and Coder 3B has none).

Two details worth knowing. Llama's and Gemma's tokenizers prepend a BOS on every
`encode()`, so prompts are now encoded without the tokenizer's special tokens and the format writes BOS
itself. And LFM3, even with thinking off (`<think></think>` in the prompt), sometimes writes a draft answer,
then `</think>`, then the answer again. Its template drops everything before `</think>` when it renders
history; the engine keeps each turn exactly as generated, so the template check stops at that turn with a
note, and `splitReply()` shows only the text after the stray tag.

### The reference, and int8 activations

Three exports (Llama 3.2, LFM3, Aion) set `accuracy_level=4` on every MatMulNBits. Native onnxruntime's CPU
EP then quantizes activations to int8 inside each matmul; the WASM kernel never does. Most of the misses in
the table are this, not the browser path. `bench/native_ref.py --exact` clears the attribute, so the
reference computes in fp32 like the kernel:

| Model | Reference: native, as exported | Reference: native, fp32 (`--exact`) |
|---|---|---|
| LFM3 1.7B | 133/135 | 107/107 |
| Llama 3.2 1B | 91/93 | 90/91 (one near-tie, from `tie8`'s 8-bit embedding) |
| Aion 2.3B | 72/84 against the fp16 original; 76/84 against the fp32 graph | 80/80 |

(The counts differ because each reference generates its own continuation.) Aion is the case where it
matters: its original computes in fp16, so no native run of it is like-for-like with an fp32 browser
runtime. Its published reference is therefore native onnxruntime with fp32 math on the widened graph, and
80/80 shows the browser runs that graph exactly. The fp16 original agrees on 72 of 84 tokens, with misses
up to a logit margin of 0.83: that is the precision gap between fp16 and fp32 arithmetic, plus int8
activations on the native side, rather than a fault, since the widening itself changes no weight.

### KV trimming with per-layer RoPE

Trimming re-rotates the retained keys (section 6b), which needs each layer's RoPE frequencies. Gemma 3
uses base 10,000 on its sliding layers and 1,000,000 on its global ones, and Llama 3.x rescales the low
frequencies (`rope_type: llama3`). `ropeTables()` now reads both from `config.json`.
`bench/kv_trim.mjs --rotation` checks the result: prefill 91 tokens, trim to 4 + 24, and compare layer 0's
keys with a fresh prefill of exactly those 28 tokens. Layer-0 keys depend only on token and position, so
they must agree to rounding:

| Model | Max relative error |
|---|---|
| Gemma 3 270M / 1B | 5.8e-7 / 1.2e-6 |
| Llama 3.2 1B / 3B | 1.4e-6 / 1.2e-6 |
| Qwen3 1.7B, Qwen2.5 1.5B | 1.0e-7, 9.6e-8 |
| Gemma 3 270M with its sliding base deliberately set to 1,000,000 | 0.42 (FAIL) |

That last row is the control, and it is now a mode rather than a hand edit: `bench/kv_trim.mjs <model>
--negative` rebuilds the engine with a RoPE base that is wrong on purpose and requires the rotation check
to fail. It reproduces the 0.42 above, and it is the thing to run before trusting a `--rotation` pass on a
schedule nobody has checked before -- a comparison that cannot discriminate passes just as readily as a
correct one. Where a model has per-layer-type bases the spoiler gives the sliding layers the global base,
which is the realistic mistake; where there is a single base it is divided by 100, since `inv[0]` is 1
whatever theta is and *raising* theta shrinks the very angles that ought to diverge. Measured: 424x the
check's own 1e-3 bar on Gemma 3 270M, 687x on Llama 3.2 1B, 46x on Qwen2.5 1.5B.

Three models refuse to trim, and `trimBlocked` distinguishes them, because the reasons are not the same
kind of limit. Qwen3.5 carries a Gated DeltaNet accumulator (`past_recurrent.N`, `[1, 16, 128, 128]`) with
no sequence axis: there is nothing to slice, and no implementation effort changes that. Aion's
full-attention layers use YaRN and LFM3's use `partial_rotary_factor: 0.5`, neither of which this
re-rotation reproduces -- both are limits of `ropeTables`, not of the method, and both schedules are
deterministic enough to add.

LFM3 is worth separating from Qwen3.5 explicitly, because being a hybrid is not what blocks it. Its state
is `past_conv.N`, `[1, 6, 2048]` for `conv_L_cache: 7` -- six recent activations of a position-agnostic
short convolution, all of which survive any sane trim. The engine therefore refuses only for an unbounded
accumulator and lets a conv-only hybrid be judged on its RoPE like any other model, which is how LFM3
comes to report the reason that is actually true of it.

Layer 0 covers only one RoPE base per model; the global layers use the same code with a different base.
