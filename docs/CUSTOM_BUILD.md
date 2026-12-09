# Custom ORT-web build

Build onnxruntime-web v1.30.0 from its C++ source with a WASM SIMD kernel for `MatMulNBits`, install the
resulting `.wasm` into this repo, and prove Qwen2.5 1.5B runs correctly and faster on the WASM CPU path.

**This has been run.** On an 8-core M1 Pro the whole build takes about 20 minutes and the result is in
`vendor/ort-custom/`, so you can skip to step 4 and install it. Every measurement is in FINDINGS.md
section 5: 32/32 greedy tokens, 5.39 tok/s at one thread and 20.8 at six (from 0.20), a 230 ms decode step
(from 5,248), and no heap growth at all when decoding starts (the stock build added ~890 MB per step).

Step 2 still validates the kernel in isolation before anything touches ORT, so a kernel bug surfaces in
seconds rather than after a long build. Run it after any change to the kernel header.

## Why this change, and only this change

FINDINGS.md section 4 measured the stock 1.30.0 WASM build: `MatMulNBits` is 99.3% of each decode step,
and decode runs at 0.20 tok/s. Reading `onnxruntime/contrib_ops/cpu/quantization/matmul_nbits.cc` at
v1.30.0 shows why. WASM has no MLAS QNBit GEMM, so `PrePack` leaves B unpacked and every call goes through
`MatMulNBits<float>::ComputeBUnpacked`, which:

1. allocates a fresh fp32 buffer of `K_ * N_` floats (933 MB for the lm_head),
2. dequantizes all of B into it with `MlasDequantizeBlockwise`,
3. runs a full SGEMM.

That is both the slowness and the ~900 MB heap jump on the first decode step.

The custom build adds two things and changes nothing else:

- `custom/matmul_nbits_wasm_simd.h`: a header-only WASM SIMD kernel that reads the quantized weights
  directly. It covers 4-bit and 8-bit weights, an absent or packed-uint8 zero-point input, block sizes
  that are a multiple of 32 (4-bit) or 16 (8-bit), and up to 4 activation rows per weight pass so prefill
  reuses decoded weights.
- `custom/apply_patch.py`: inserts a guarded fast path at the top of `ComputeBUnpacked<float>`, before the
  buffer allocation. Anything the kernel does not cover falls through to the original code.

The JS stays npm `onnxruntime-web` 1.30.0. Only `ort-wasm-simd-threaded.{mjs,wasm}` is replaced, which is
the pair that `ort.node.min.mjs` (Node) and `ort.wasm.min.mjs` (browsers) load. The WebGPU path keeps the
stock JSPI artifact, because on WebGPU the matmuls run as GPU shaders and never reach this code.

## Pass criteria

| Metric | Stock 1.30.0 (sandbox, 1 vCPU) | Custom build must reach |
|---|---|---|
| Greedy tokens vs `refs/reference.json` | 8/8 (Node), 32/32 | same |
| Decode speed, Node, 1 thread | 0.20 tok/s | at least 2 tok/s |
| One decode step (`bench/profile_wasm.mjs`) | 5,248 ms | under 500 ms |
| WASM heap growth on first decode step | about +890 MB | under 50 MB |
| Heap across a 6-turn chat | not measured | flat after load |
| Browser: workbench Worker, WASM EP | 0.2 tok/s class | same tokens, same speedup |
| Kernel log line | absent | "ort-web-custom: WASM SIMD MatMulNBits kernel active" |

Results on an 8-core M1 Pro are in FINDINGS.md section 5: every row above is met, most of them by a wide
margin (5.46 tok/s at one thread, 20.8 at six, 223 ms per step, and no heap growth at all). The stock
column was measured on a 1 vCPU sandbox, so it is a "before" for the code path, not a same-host control;
for a same-host baseline run `custom/install.sh restore` first, since the npm artifact *is* stock 1.30.0.

The speed targets were estimates when written. Each token reads about 1 GB of weights (0.65 GB of 4-bit layers plus
the 233 MB 8-bit lm_head, plus scales), so a memory-bound kernel should land in the 2 to 10 tok/s range
single-threaded. Step 2 replaces the estimate with measurements.

## Prerequisites

- Linux or macOS, 8 or more cores, 16 GB RAM, about 20 GB free disk. The ORT link step is memory hungry.
- git, Python 3.10+, a recent CMake (build.py reports if it is too old), Node 20+ (22 was used so far).
- This repo set up per the README: `npm install`, `python3 tools/convert.py`, and
  `python3 tools/verify.py` passing (32/32).

## Step 1: toolchain (about 15 minutes, unmeasured estimate)

ORT v1.30.0 defaults to emsdk 4.0.23 (`--emsdk_version` in `tools/ci_build/build_args.py`). The build
script clones ORT and initializes its emsdk submodule; `build.py` installs and activates that version on
first run. Step 2 needs emcc before the ORT build, so install the same version once by hand:

```sh
cd ..                                    # next to the repo
git clone --depth 1 --branch v1.30.0 https://github.com/microsoft/onnxruntime ort-build/onnxruntime
git -C ort-build/onnxruntime submodule update --init --depth 1 cmake/external/emsdk
cd ort-build/onnxruntime/cmake/external/emsdk
./emsdk install 4.0.23 && ./emsdk activate 4.0.23
source ./emsdk_env.sh && emcc --version    # expect 4.0.23
cd -  # back
```

`custom/build_ort_wasm.sh` reuses this checkout because it defaults to `WORK=../ort-build`.

## Step 2: prove the kernel standalone (about 10 minutes)

From the repo root, with `emsdk_env.sh` sourced:

```sh
mkdir -p custom/build
em++ -O3 -msimd128 -std=c++17 -Icustom custom/kernel_test.cc -o custom/build/kernel_test.mjs \
  -sMODULARIZE -sEXPORT_ES6 -sENVIRONMENT=node -sALLOW_MEMORY_GROWTH -sMAXIMUM_MEMORY=4294967296 \
  -sEXPORTED_FUNCTIONS=_run,_supported,_zp_stride,_scratch_floats,_malloc,_free \
  -sEXPORTED_RUNTIME_METHODS=HEAPU8,HEAPF32
node custom/kernel_test.mjs
```

It runs the model's real shapes against a float64 reference on 200 random outputs each, and prints time
per call next to ORT's measured fallback time:

```
down_proj                  M=1   <ms>  (ORT fallback 52 ms, <x>x)   rel err <e> ok
gate_proj / up_proj        M=1   ...   (ORT fallback 50 ms, ...)
q_proj / o_proj            M=1   ...
lm_head (8-bit)            M=1   ...   (ORT fallback 980 ms, ...)
down_proj, prefill M=40    M=40  ...
```

Pass: every row `ok` (relative error under 1e-4). Timings are printed but not enforced unless you set
`KERNEL_SPEED_GATE=1`; the budgets are calibrated on an 8-core M1 Pro, and a slower host will miss them
with a perfectly correct kernel, which is why CI gates correctness only. Do not continue on a failure.
If the error is large, check nibble order first (low nibble is the even element), then the zero point
(8 for 4-bit, 128 for 8-bit). If it is correct but slow, try `-mrelaxed-simd` with
`wasm_f32x4_relaxed_madd` in place of mul plus add, and compare. ORT's build also has
`--enable_wasm_relaxed_simd`, but it narrows browser support.

## Step 3: build ORT with the kernel (first build roughly 30 to 90 minutes on 8 cores; unmeasured)

```sh
custom/build_ort_wasm.sh custom
```

It clones v1.30.0 if needed, runs `custom/apply_patch.py` (which asserts its anchors exist exactly once,
so a different ORT version fails loudly), then:

```
./build.sh --config Release --build_wasm --enable_wasm_simd --enable_wasm_threads \
  --skip_tests --enable_wasm_api_exception_catching --parallel --build_dir ../ort-build/build-custom
```

and copies `ort-wasm-simd-threaded.mjs` and `.wasm` to `vendor/ort-custom/`. These flags follow
`build_args.py` at v1.30.0. Cross-check them against the web CI definitions under `.github/workflows/` or
`tools/ci_build/github/` if the JS later rejects the artifact.

If the link step runs out of memory, lower parallelism with `--parallel 2`, and do not add `--enable_lto`.
After the first build, editing the kernel only recompiles `matmul_nbits.cc`, so iterations take minutes.

Optional: `custom/build_ort_wasm.sh stock` builds the unmodified source into `vendor/ort-stock/`. Use it
only if step 5 fails, to tell a toolchain problem from a patch problem. The stock build should reproduce
the npm numbers (0.20 tok/s, 8/8 tokens).

CI runs the same build on a GitHub Actions runner: see `.github/workflows/ort-wasm-build.yml`. Standard
runners are 4-core / 16 GB for public repositories and 2-core / 7 GB for private ones; the workflow picks
`--parallel` 4 or 2 from the repository's visibility unless you pass one, and reclaims ~25 GB of
preinstalled toolchains first.

## Step 4: install

```sh
custom/install.sh vendor/ort-custom     # swaps dist/ort-wasm-simd-threaded.{mjs,wasm}, keeps *.npm backups
custom/install.sh restore               # undo
```

The glue `.mjs` and the `.wasm` must come from the same build. Mixing a custom `.wasm` with npm's `.mjs`
fails at instantiation with missing imports or exports. Always build from the tag that matches the npm
package version (1.30.0 here).

## Step 5: prove it

### 5a. Node, correctness and speed

```sh
node --expose-gc bench/node_run.mjs model exact
```

Expect the log line `ort-web-custom: WASM SIMD MatMulNBits kernel active`, then:

```
loaded in ...s, wasm heap ~1150 MB, rss ...
exact: 8/8 tokens match, <tok/s>, heap ~1150 MB      <- stock showed 0.20 tok/s and heap 2034 MB
```

For the 32-token check, change `const n = 8` to `32` in `bench/node_run.mjs`. It is cheap now.

### 5b. Where the time goes now

```sh
node bench/profile_wasm.mjs model
```

The stock build spent 5,248 ms per step, 99.3% of it in `MatMulNBits`. With the kernel, `MatMulNBits` is
still about 90% of a decode step (FINDINGS.md section 5).

### 5c. Heap across a conversation

```sh
node --expose-gc bench/node_run.mjs model chat 6 48
```

Pass: `wasm heap` identical on every turn after load.

### 5d. Browser, inside the workbench Worker

Add one option to the bundle select in `workbench/index.html`:

```html
<option value="ort.wasm.min.mjs">WASM only (loads the installed CPU artifact)</option>
```

Then run headless (no GPU needed for the WASM EP):

```sh
bench/run_headless.sh --ep wasm --bundle ort.wasm.min.mjs --verify 8 \
  --chat "Explain in two sentences why the sky is blue."
```

or open `http://localhost:8765/workbench/`, pick WASM plus that bundle, load, verify, and chat. The heap
ribbon should stay flat. The browser console shows the kernel log line.

### 5e. Threads (optional)

`serve.py` already sends COOP/COEP, so `SharedArrayBuffer` works. In `workbench/worker.mjs`, set
`ort.env.wasm.numThreads = navigator.hardwareConcurrency - 1` when `ep === 'wasm'` (keep 1 for WebGPU).
The kernel splits N into 64-column tasks through ORT's thread pool, so decode should scale until memory
bandwidth saturates. Record tok/s at 1, 2, 4 and 8 threads.

## Step 6: record and ship

- Add a "custom build" column to the FINDINGS.md section 4 table with every number from step 5.
- Commit `vendor/ort-custom/` (the `.wasm` should be well under GitHub's 100 MB limit; check its size)
  or attach it to a GitHub release and document the download.
- Point the workbench's WASM option at `vendor/ort-custom/` without touching `node_modules`, by setting
  this in the worker before the first session:

```js
ort.env.wasm.wasmPaths = {
  mjs: new URL('../vendor/ort-custom/ort-wasm-simd-threaded.mjs', import.meta.url).href,
  wasm: new URL('../vendor/ort-custom/ort-wasm-simd-threaded.wasm', import.meta.url).href,
};
```

## Step 7: upstream (after step 5 passes)

The hook in `ComputeBUnpacked` is the fastest route to proof, not the shape upstream will want.
The upstream-quality version:

1. Implement a WASM SIMD `MLAS_QNBIT_GEMM_DISPATCH` in `onnxruntime/core/mlas/lib/` (M=1 kernel plus the
   dequantize-for-SGEMM path for larger M), modeled on the NEON fp32 dispatch.
2. Register it in the WASM branch of MLAS platform init so `MlasIsQNBitGemmAvailable` returns true and
   weights get prepacked once at load.
3. Run the existing MatMulNBits tests under the WASM test runner, add block sizes 32 to 256.
4. Open the PR citing microsoft/onnxruntime#23004 (MatMulNBits 10x slower than DynamicQuantizeMatMul on
   small LLMs) and #28551 (the fallback path).

## Getting the onnxruntime source

The source is a submodule of this repository, `third_party/onnxruntime/src`, pointing at upstream
`microsoft/onnxruntime` at tag `v1.30.0` (commit `f2c39fe2`).

Upstream was unreachable from about 2026-11-18 to 2026-12-05, and this repository used a local mirror
during that window. The submodule now points at upstream again; the tree checks below are what make the
two interchangeable.

```sh
git submodule update --init third_party/onnxruntime/src    # ~250 MB, once
custom/build_ort_wasm.sh custom
```

The build script clones the submodule into `$WORK/onnxruntime` (default `../ort-build`) and patches that
copy, so the submodule itself stays clean. Before building it checks that the `onnxruntime/` source tree is
v1.30.0's (`4d6fa476bbec05aedbd15343ba7dd595ab410226`, upstream commit `f2c39fe2`) and that the whole tree
is upstream's. It will not build anything else. The `onnxruntime/` tree check is the durable one: it holds
for upstream and for any faithful copy of the tag, whereas the whole-tree check is layout-sensitive, so a
mirror that adds a file needs its root tree added to `ORT_TREES`.

- `ORT_REPO=<url-or-path>` builds from any other clone that carries `v1.30.0`. In GitHub Actions, set the
  repository variable `ORT_REPO`.
- An existing checkout in `$WORK/onnxruntime` is used as is (it still has to pass the check).
- Nothing else needs the source. `onnxruntime-web@1.30.0` on npm and the `onnxruntime` wheels on PyPI are
  unaffected, and the dependencies ORT's CMake fetches from other `microsoft/` repositories (GSL,
  mimalloc) still resolve.

## Troubleshooting

| Symptom | Likely cause and fix |
|---|---|
| `apply_patch.py` exits on an anchor | ORT source is not v1.30.0; check out the tag or patch by hand at the start of `ComputeBUnpacked<float>` |
| Build fails in the new header | Wrong intrinsic name for this emsdk; compare with clang's header at `upstream/lib/clang/*/include/wasm_simd128.h` inside emsdk |
| No kernel log line, same speed | First check the loaded bundle: only `ort.wasm.min.mjs` and `ort.node.min.mjs` request the artifact `install.sh` swaps, and the CPU EP runs happily inside the JSPI one. Then check the guard: `reorder_idx` absent, `column_wise_quant_`, `lda == K`, zero points absent or uint8, `Supported(nbits, K, block_size)` |
| Instantiation error after install | `.mjs` and `.wasm` from different builds or versions; reinstall both from one build |
| Tokens diverge from the reference | Kernel math; rerun step 2 on the failing shape, then diff step-0 logits against the stock build |
| Link step killed | Out of memory; `--parallel 2` or a bigger machine |
| `SharedArrayBuffer` errors in the browser | Page not served by `serve.py` (missing COOP/COEP) |

## Effort

Unmeasured estimates: toolchain 15 minutes; kernel test 10 minutes plus any fixes; first ORT build 30 to
90 minutes on 8 cores (much longer on fewer); proofs 30 minutes.
