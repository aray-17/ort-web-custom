# vendor/

A prebuilt onnxruntime-web CPU WASM artifact (`ort-wasm-simd-threaded.{mjs,wasm}`), compiled from the
onnxruntime **v1.30.0** source with this repo's patch applied:

| Directory | Built with | Kernel |
|---|---|---|
| `ort-custom/` | `custom/build_ort_wasm.sh custom` | WASM SIMD `MatMulNBits` hook |

The workbench loads it directly through `ort.env.wasm.wasmPaths`, so nothing needs installing to try it.
To make the plain `onnxruntime-web` import use it, `custom/install.sh vendor/ort-custom`; or rebuild it
yourself (docs/CUSTOM_BUILD.md).

## Provenance

| | |
|---|---|
| Source | onnxruntime `v1.30.0` (upstream commit `f2c39fe2f838cf35ce7da92824f5a5e3ee6e88a7`; `onnxruntime/` tree `4d6fa476bbec05aedbd15343ba7dd595ab410226`) plus `custom/ort-v1.30.0-wasm-matmulnbits.patch` |
| Toolchain | emsdk 4.0.23, Release, `--enable_wasm_simd --enable_wasm_threads --enable_wasm_api_exception_catching` |
| Built | 2026-11-19, on macOS (Apple M1 Pro) |
| `ort-wasm-simd-threaded.mjs` | sha256 `296be7cbc5b9aa09e1476b883c432e3be7aa9ef7b6e1f2b2f46145a42fd498d0` |
| `ort-wasm-simd-threaded.wasm` | sha256 `668002c7593154076764f784ca4f1c5b18a885f28f09f827da4c92bcde502721` |

The build remaps the build directory to `/ort-build` (`-ffile-prefix-map`), so the binaries carry no
builder-specific paths. A rebuild is not guaranteed to be byte-identical (toolchain and ccache state differ
between machines); `bench/kernel_active.mjs` and `bench/check_ref.mjs` are how to check one.

## Licence

These binaries are onnxruntime, which is MIT licensed by Microsoft
([`ONNXRUNTIME-LICENSE`](ONNXRUNTIME-LICENSE)), and they statically include third-party components
(abseil, protobuf, onnx, re2, Eigen and others) under their own licences, reproduced in
[`ThirdPartyNotices.txt`](ThirdPartyNotices.txt). Both files come unmodified from the v1.30.0 source tree.
Redistributing either artifact means redistributing those two files with it; `tools/package.sh` does.
The patch and kernel sources in `custom/` are this repo's own, under its top-level Apache 2.0 licence (see
`NOTICE` for how the two licences sit together).
