#!/usr/bin/env bash
# Produce a reviewable git .patch of the ort-web-custom change against a clean onnxruntime checkout.
#
# Two ways to carry this change across an onnxruntime upgrade, and they complement each other:
#   * custom/apply_patch.py  -- anchor-based. Tolerates unrelated edits around the insertion points and
#                               fails loudly if an anchor moves or an identifier it needs disappears.
#   * this .patch            -- exact. `git apply` tells you precisely which hunks no longer fit, which is
#                               what you want when reviewing what a new ORT release changed underneath you.
#
# Usage: custom/make_patch.sh [onnxruntime-checkout] [output.patch]
# Default checkout: ../ort-build/onnxruntime   Default output: custom/ort-<tag>-wasm-matmulnbits.patch
set -euo pipefail

REPO=$(cd "$(dirname "$0")/.." && pwd)
ORT=${1:-$REPO/../ort-build/onnxruntime}
[ -d "$ORT/.git" ] || { echo "$ORT is not a git checkout" >&2; exit 1; }

# Prefer a release tag like v1.30.0 over side tags such as plugin-ep-webgpu/v0.4.0 that can point at the
# same commit, and flatten any slash so the result is a usable filename.
TAG=$(git -C "$ORT" tag --points-at HEAD 2>/dev/null | grep -E '^v[0-9]' | head -1)
[ -n "$TAG" ] || TAG=$(git -C "$ORT" rev-parse --short HEAD)
TAG=${TAG//\//-}
OUT=${2:-$REPO/custom/ort-$TAG-wasm-matmulnbits.patch}

# Start from pristine source so the diff contains only this change.
git -C "$ORT" checkout -- onnxruntime/contrib_ops/cpu/quantization/matmul_nbits.cc
python3 "$REPO/custom/apply_patch.py" "$ORT" >/dev/null

{
  echo "# ort-web-custom: WASM SIMD MatMulNBits kernel for onnxruntime-web"
  echo "# Generated against onnxruntime $TAG by custom/make_patch.sh -- do not edit by hand."
  echo "# Apply with:  git apply --directory=. this.patch   (from the onnxruntime checkout root)"
  echo "# The new file onnxruntime/contrib_ops/cpu/quantization/matmul_nbits_wasm_simd.h is included."
  echo "#"
  git -C "$ORT" diff -- onnxruntime/contrib_ops/cpu/quantization/matmul_nbits.cc
  # The kernel header is untracked in the ORT tree, so diff it into existence explicitly.
  git -C "$ORT" diff --no-index -- /dev/null \
    onnxruntime/contrib_ops/cpu/quantization/matmul_nbits_wasm_simd.h || true
} > "$OUT"

echo "wrote $OUT ($(wc -l < "$OUT") lines)"
echo "verify with:  git -C $ORT checkout -- onnxruntime/contrib_ops/cpu/quantization/matmul_nbits.cc && \\"
echo "              rm -f $ORT/onnxruntime/contrib_ops/cpu/quantization/matmul_nbits_wasm_simd.h && \\"
echo "              git -C $ORT apply --check $OUT && echo 'patch applies cleanly'"
