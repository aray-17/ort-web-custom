# Building the runtime

How to build onnxruntime-web v1.30.0 from its C++ source with the WASM SIMD `MatMulNBits` kernel, install the
result, and check it.

You only need this to change the kernel or the patch. The built runtime is committed in `vendor/ort-custom/`; to
use it from `node_modules`, go to [step 4](#step-4-install).

## What the patch changes

In the stock build, `MatMulNBits` is 99.3% of each decode step and decoding runs at 0.20 tok/s (FINDINGS.md
section 4). The cause is in `onnxruntime/contrib_ops/cpu/quantization/matmul_nbits.cc`. WebAssembly has no MLAS
quantized GEMM, so `PrePack` leaves the weights B unpacked and every call goes through
`MatMulNBits<float>::ComputeBUnpacked`, which:

1. allocates an fp32 buffer of `K_ * N_` floats (933 MB for the lm_head),
2. dequantizes all of B into it with `MlasDequantizeBlockwise`,
3. runs a full SGEMM.

The custom build adds two things:

- `custom/matmul_nbits_wasm_simd.h`: a header-only WASM SIMD kernel that reads the quantized weights directly. It
  covers 4-bit and 8-bit weights, an absent or packed-uint8 zero-point input, and block sizes that are a multiple
  of 32 (4-bit) or 16 (8-bit). It handles up to 4 activation rows per pass over the weights, so prefill reuses
  decoded weights.
- `custom/apply_patch.py`: inserts a guarded fast path at the top of `ComputeBUnpacked<float>`, before the buffer
  is allocated. Anything the kernel does not cover falls through to the original code.

The JavaScript stays npm `onnxruntime-web` 1.30.0. Only `ort-wasm-simd-threaded.{mjs,wasm}` is replaced, the pair
that `ort.node.min.mjs` (Node) and `ort.wasm.min.mjs` (browsers) load. WebGPU keeps the stock JSPI file, because
there the matmuls run as GPU shaders and never reach this code.

## What to expect

A correct build should give roughly these figures for Qwen2.5 1.5B (FINDINGS.md section 5):

| Metric | Stock 1.30.0 (1 vCPU sandbox) | Custom build (8-core M1 Pro) |
|---|---|---|
| Greedy tokens vs `refs/reference.json` | 32/32 | 32/32 |
| Decode, Node, 1 thread | 0.20 tok/s | 5.39 tok/s |
| Decode, Node, 6 threads | | 20.8 tok/s |
| One decode step (`bench/profile_wasm.mjs`) | 5,248 ms | 230 ms |
| Heap growth on the first decode step | about +890 MB | 0 MB |
| Kernel log line | absent | "ort-web-custom: WASM SIMD MatMulNBits kernel active" |

The two columns come from different machines. For a baseline on your own machine, run
`custom/install.sh restore` first; the npm files are stock 1.30.0.

## Prerequisites

- Linux or macOS, 8 or more cores, 16 GB RAM, about 20 GB of free disk. The link step needs the memory.
- git, Python 3.10+, Node 20+ and a recent CMake (`build.py` reports if yours is too old).
- This repository set up as in the README: `npm install`, `python3 tools/convert.py`, and
  `python3 tools/verify.py` passing (32/32).

## Step 1: toolchain

ORT v1.30.0 defaults to emsdk 4.0.23 (`--emsdk_version` in `tools/ci_build/build_args.py`). `build.py` installs it
on the first run, but step 2 needs emcc before that, so install the same version by hand:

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

## Step 2: test the kernel on its own

This finds a kernel bug in seconds instead of after a full build. Run it after any change to the kernel header,
from the repo root with `emsdk_env.sh` sourced:

```sh
mkdir -p custom/build
em++ -O3 -msimd128 -std=c++17 -Icustom custom/kernel_test.cc -o custom/build/kernel_test.mjs \
  -sMODULARIZE -sEXPORT_ES6 -sENVIRONMENT=node -sALLOW_MEMORY_GROWTH -sMAXIMUM_MEMORY=4294967296 \
  -sEXPORTED_FUNCTIONS=_run,_supported,_zp_stride,_scratch_floats,_malloc,_free \
  -sEXPORTED_RUNTIME_METHODS=HEAPU8,HEAPF32
node custom/kernel_test.mjs
```

It compares the kernel with a float64 reference: every output for small shapes, and 400 random outputs plus the
edges for the model's real shapes. It prints the time per call next to ORT's measured fallback time:

```
down_proj                  M=1   <ms>  (ORT fallback 52 ms, <x>x)   rel err <e> ok
gate_proj / up_proj        M=1   ...   (ORT fallback 50 ms, ...)
q_proj / o_proj            M=1   ...
lm_head (8-bit)            M=1   ...   (ORT fallback 980 ms, ...)
down_proj, prefill M=40    M=40  ...
```

Every row should say `ok` (relative error under 1e-4). Do not continue if one does not. For a large error, check
nibble order first (the low nibble is the even element), then the zero point (8 for 4-bit, 128 for 8-bit).

Timings are printed but not enforced, because the budgets are calibrated on an 8-core M1 Pro. Set
`KERNEL_SPEED_GATE=1` to enforce them.

## Step 3: build onnxruntime with the kernel

```sh
custom/build_ort_wasm.sh custom
```

This takes about 20 minutes at `--parallel 6` on an 8-core M1 Pro. The script fetches the source if needed, runs
`custom/apply_patch.py` (which stops if any anchor is not found exactly once), then runs:

```
./build.sh --config Release --build_wasm --enable_wasm_simd --enable_wasm_threads \
  --skip_tests --enable_wasm_api_exception_catching --parallel --build_dir ../ort-build/build-custom
```

and copies `ort-wasm-simd-threaded.mjs` and `.wasm` to `vendor/ort-custom/`.

If the link step runs out of memory, pass `--parallel 2`. Do not add `--enable_lto`, which needs more. After the
first build, editing the kernel recompiles only `matmul_nbits.cc`, which takes minutes.

`custom/build_ort_wasm.sh stock` builds the unmodified source into `vendor/ort-stock/`. If step 5 fails, use it to
tell a toolchain problem from a patch problem: it should reproduce the npm numbers (0.20 tok/s, 8/8 tokens).

`.github/workflows/ort-wasm-build.yml` runs the same build on a GitHub Actions runner. It picks `--parallel` 4 for a
public repository (4 cores, 16 GB) or 2 for a private one (2 cores, 7 GB) unless you pass a value, and first frees
about 25 GB of preinstalled toolchains.

## Step 4: install

```sh
custom/install.sh vendor/ort-custom     # swaps dist/ort-wasm-simd-threaded.{mjs,wasm}, keeps *.npm backups
custom/install.sh restore               # undo
```

The `.mjs` and the `.wasm` must come from the same build, made from the tag that matches the npm package version
(1.30.0 here). A mixed pair fails at instantiation with missing imports or exports.

The workbench does not need this step. It loads `vendor/ort-custom/` directly through `ort.env.wasm.wasmPaths`.

## Step 5: check the build

**Tokens and speed, in Node:**

```sh
node --expose-gc bench/node_run.mjs model exact          # prefix with N=32 for the 32-token check
```

Expect the log line `ort-web-custom: WASM SIMD MatMulNBits kernel active`, then:

```
loaded in ...s, wasm heap ~1150 MB, rss ...
exact: 8/8 tokens match, <tok/s>, heap ~1150 MB
```

The stock build ends with a 2,034 MB heap.

**Where the time goes:** `node bench/profile_wasm.mjs model`. `MatMulNBits` should still be about 90% of a much
shorter decode step.

**Heap across a conversation:** `node --expose-gc bench/node_run.mjs model chat 6 48`. The `wasm heap` figure should
be the same on every turn after load.

**In the browser:**

```sh
bench/run_headless.sh --ep wasm --bundle ort.wasm.min.mjs --verify 8 \
  --chat "Explain in two sentences why the sky is blue."
```

Or open `http://localhost:8765/workbench/`, pick **WASM CPU**, load, verify and chat. The heap ribbon should stay
flat, and the browser console shows the kernel log line.

## Taking this upstream

The hook in `ComputeBUnpacked` is not the form upstream would accept. That would be a WASM SIMD
`MLAS_QNBIT_GEMM_DISPATCH` in `onnxruntime/core/mlas/lib/`, modeled on the NEON fp32 one and registered in the WASM
branch of MLAS platform init, so that `MlasIsQNBitGemmAvailable` returns true and weights are packed once at load.
A version of this was built and measured slower here (FINDINGS.md section 5b).

The related upstream issues are microsoft/onnxruntime#23004 (MatMulNBits 10x slower than DynamicQuantizeMatMul on
small LLMs) and #28551 (the fallback path).

## Getting the onnxruntime source

The source is a submodule, `third_party/onnxruntime/src`, pointing at upstream `microsoft/onnxruntime` at tag
`v1.30.0` (commit `f2c39fe2`).

```sh
git submodule update --init third_party/onnxruntime/src    # ~250 MB, once
custom/build_ort_wasm.sh custom
```

The build script clones the submodule into `$WORK/onnxruntime` (default `../ort-build`) and patches that copy, so
the submodule stays clean. Before building it checks two things: that the `onnxruntime/` source tree is v1.30.0's
(`4d6fa476bbec05aedbd15343ba7dd595ab410226`), and that the whole tree is upstream's. A mirror that adds files
passes the first check but needs its root tree added to `ORT_TREES`.

- `ORT_REPO=<url-or-path>` builds from any other clone that has `v1.30.0`. In GitHub Actions, set the repository
  variable `ORT_REPO`.
- An existing checkout in `$WORK/onnxruntime` is used as is, and still has to pass the checks.

## Troubleshooting

| Symptom | Likely cause and fix |
|---|---|
| `apply_patch.py` exits on an anchor | The source is not v1.30.0. Check out the tag, or patch by hand at the start of `ComputeBUnpacked<float>`. |
| Build fails in the new header | An intrinsic has a different name in this emsdk. Compare with `upstream/lib/clang/*/include/wasm_simd128.h` inside emsdk. |
| No kernel log line, same speed | Check the bundle: only `ort.wasm.min.mjs` and `ort.node.min.mjs` load the files `install.sh` swaps. Then check the guard: `reorder_idx` absent, `column_wise_quant_`, `lda == K`, zero points absent or uint8, `Supported(nbits, K, block_size)`. |
| Instantiation error after install | The `.mjs` and `.wasm` are from different builds or versions. Reinstall both from one build. |
| Tokens differ from the reference | A kernel error. Rerun step 2 on the failing shape, then compare step-0 logits with the stock build. |
| Link step killed | Out of memory. Use `--parallel 2` or a bigger machine. |
| `SharedArrayBuffer` errors in the browser | The page was not served by `serve.py` (missing COOP/COEP). |
