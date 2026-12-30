#!/usr/bin/env bash
# Assemble a drop-in bundle for another project: the built WASM artifact, the decode engine, and the
# patch sources needed to rebuild or extend it later.
#
#   tools/package.sh [outdir]
#
# Default outdir: dist/ort-web-custom
#
# What you get is self-contained: copy the directory into your app, serve it with COOP/COEP, point
# ort.env.wasm.wasmPaths at runtime/, and import engine.mjs. The model is NOT included -- generate it with
# tools/convert.py and host it yourself.
set -euo pipefail

REPO=$(cd "$(dirname "$0")/.." && pwd)
OUT=${1:-$REPO/dist/ort-web-custom}
SRC_DIR="$REPO/vendor/ort-custom"

for f in ort-wasm-simd-threaded.mjs ort-wasm-simd-threaded.wasm; do
  [ -f "$SRC_DIR/$f" ] || {
    echo "$SRC_DIR/$f missing. Build it first:" >&2
    echo "  custom/build_ort_wasm.sh custom" >&2
    exit 1
  }
done

rm -rf "$OUT"
mkdir -p "$OUT/runtime" "$OUT/patch" "$OUT/tools"

cp "$SRC_DIR"/ort-wasm-simd-threaded.{mjs,wasm} "$OUT/runtime/"
# The runtime is compiled onnxruntime: its licence and third-party notices travel with the binary.
cp "$REPO/vendor/ONNXRUNTIME-LICENSE" "$REPO/vendor/ThirdPartyNotices.txt" "$OUT/runtime/"
cp "$REPO/LICENSE" "$REPO/NOTICE" "$OUT/"
# The declarations travel with the module: TypeScript resolves engine.mjs to engine.d.mts, so a consumer
# gets a checked API rather than `any` without configuring anything.
cp "$REPO/src/engine.mjs" "$REPO/src/engine.d.mts" "$OUT/"
cp "$REPO/bench/refcheck.mjs" "$OUT/tools/"

# Without these the bundle is a runtime with nothing to run: the model is not shipped, so the consumer
# needs the means to produce it.
cp "$REPO/tools/convert.py" "$REPO/tools/shard_external.py" "$OUT/tools/"
cp "$REPO/bench/kernel_active.mjs" "$REPO/bench/make_tiny_nbits.py" "$OUT/tools/"

# Everything needed to rebuild this artifact, or to re-base it onto a newer onnxruntime.
cp "$REPO/custom/apply_patch.py" \
   "$REPO/custom/matmul_nbits_wasm_simd.h" \
   "$REPO/custom/matmul_nbits_wasm_hook.inc" \
   "$REPO/custom/matmul_nbits_wasm_includes.inc" \
   "$REPO/custom/build_ort_wasm.sh" \
   "$REPO/custom/install.sh" \
   "$OUT/patch/"
cp "$REPO"/custom/*.patch "$OUT/patch/" 2>/dev/null || true

sha256() {
  if command -v sha256sum >/dev/null 2>&1; then sha256sum "$@"; else shasum -a 256 "$@"; fi
}

ORT_VERSION=$(node -p "require('$REPO/node_modules/onnxruntime-web/package.json').version" 2>/dev/null || echo "1.30.0")

cat > "$OUT/README.md" <<EOF
# ort-web-custom runtime bundle

A drop-in WebAssembly build of onnxruntime-web $ORT_VERSION carrying a WASM SIMD \`MatMulNBits\` kernel,
plus the decode engine and the tools to produce a model for it.

Stock onnxruntime-web has no MLAS quantized GEMM for WebAssembly, so \`MatMulNBits\` dequantizes every
weight to fp32 on every call. On Qwen2.5 1.5B that is 0.20 tok/s and a ~900 MB allocation per step. This
artifact replaces that path: 20.8 tok/s at 6 threads with a flat 1,154 MB heap.

## Contents

    runtime/ort-wasm-simd-threaded.{mjs,wasm}   the replacement CPU artifact
    engine.mjs                                  greedy decode, KV cache across turns, KV trimming
    engine.d.mts                                its TypeScript declarations
    tools/convert.py                            fetch and convert a Qwen2.5 export
    tools/shard_external.py                     split weights a browser will not fetch in one piece
    tools/kernel_active.mjs                     assert the custom kernel is actually running
    patch/                                      rebuild the artifact, or re-base it onto a newer ORT

## 1. Produce a model

Needs \`pip install onnx numpy\`. The model is not shipped; host your own copy.

\`\`\`sh
python3 tools/convert.py                       # Qwen2.5 1.5B  -> model/ (1.07 GiB)
# or an export that already has a quantized lm_head (onnxruntime-genai shape):
python3 tools/convert.py --embed-only --src <q4.onnx> --out model-3b

# Weights over ~2 GB must be sharded: a browser will not fetch a single file that big.
python3 tools/shard_external.py model-3b       # -> model.onnx_data.{0,1,2} + model.json
\`\`\`

Both write **model.json**, listing the weight files. Read it rather than assuming a layout — that one code
path serves a single-file 1.5B and a sharded 3B alike.

## 2. Serve it

Cross-origin isolation is required, or threads silently fall back to one and you lose ~4x:

    Cross-Origin-Opener-Policy: same-origin
    Cross-Origin-Embedder-Policy: require-corp

Serve \`.wasm\` as \`application/wasm\` and \`.mjs\` as \`text/javascript\`.

## 3. Run it

\`\`\`js
const ort = await import('onnxruntime-web/dist/ort.wasm.min.mjs');   // CPU. See the pairing note below.
ort.env.wasm.wasmPaths = {
  mjs:  new URL('./runtime/ort-wasm-simd-threaded.mjs',  import.meta.url).href,
  wasm: new URL('./runtime/ort-wasm-simd-threaded.wasm', import.meta.url).href,
};
ort.env.wasm.numThreads = Math.max(1, Math.min(navigator.hardwareConcurrency - 2, 8));

import { createEngine } from './engine.mjs';
const man = await (await fetch(base + '/model.json')).json();
const data = await Promise.all(man.externalData.map(async path => ({
  path, data: new Uint8Array(await (await fetch(base + '/' + path)).arrayBuffer()),
})));

const eng = await createEngine(ort, tokenizer, {
  model: new Uint8Array(await (await fetch(base + '/model.onnx')).arrayBuffer()),
  data, ep: 'wasm',
  numLayers: 28,          // 36 for Qwen2.5 Coder 3B
  autoTrim: true,         // trim the KV cache instead of stopping at maxContext
});
const r = await eng.chatTurn('Hello', 64);
await eng.dispose();      // each session owns the weights; three live sessions throw std::bad_alloc
\`\`\`

Tokenizer: this engine expects a \`@huggingface/tokenizers\` \`Tokenizer\`, but only uses
\`encode\`/\`decode\`, so any equivalent works.

## Things that will bite

- **Pair the bundle with the EP.** \`ort.wasm.min.mjs\` for \`ep: 'wasm'\`, \`ort.jspi.min.mjs\` for
  \`ep: 'webgpu'\`. The CPU EP runs happily inside the JSPI artifact, so a mismatch **succeeds while
  silently executing stock kernels** — 0.2 tok/s and no error. Derive one from the other rather than
  configuring them separately, and assert with:
  \`python3 tools/make_tiny_nbits.py && WASM_DIR=runtime node tools/kernel_active.mjs --expect-active\`
- **Never a bare \`import 'onnxruntime-web'\`** — it resolves to the deprecated JSEP build, which rejects
  an 8-bit lm_head outright.
- **Fetch weights as \`arrayBuffer()\`, not \`blob()\`.** Blobs accumulate against a storage quota; 2.14 GB
  of weights fails on the third and smallest shard. The Blob buys nothing measurable.
- **The address space is 4 GiB.** 1.15 GB goes to the 1.5B's weights, 2.2 GB to the 3B's. Budget KV
  (56 KB/token at 28 layers, 72 KB at 36) and your own allocations against what is left.
- **Mobile is untested.** 1.15 GB of heap is the obvious risk; 2.2 GB more so.

## Rebuild or extend

    ORT_REPO=<onnxruntime v1.30.0 clone> patch/build_ort_wasm.sh custom   # rebuild (~20 min on 8 cores)
    python3 patch/apply_patch.py <ort-checkout>

To put your own C++ in the artifact, see "Extending the WASM with your own C++" in docs/INTEGRATE.md.

## Provenance

Built from onnxruntime v1.30.0 with emsdk 4.0.23.

\`\`\`
$(cd "$OUT/runtime" && sha256 ort-wasm-simd-threaded.mjs ort-wasm-simd-threaded.wasm)
\`\`\`
EOF

cat > "$OUT/manifest.json" <<EOF
{
  "name": "ort-web-custom",
  "onnxruntimeWeb": "$ORT_VERSION",
  "onnxruntimeTag": "v1.30.0",
  "emsdk": "4.0.23",
  "artifact": "runtime/ort-wasm-simd-threaded.wasm",
  "replaces": "node_modules/onnxruntime-web/dist/ort-wasm-simd-threaded.wasm",
  "bundles": ["ort.wasm.min.mjs", "ort.node.min.mjs"],
  "maximumMemoryBytes": 4294967296
}
EOF

echo "packaged bundle into $OUT"
du -sh "$OUT"
find "$OUT" -type f | sed "s|$OUT|  .|" | sort
