#!/bin/bash
# Prefill and decode rates for every converted model, on the custom kernel and on stock onnxruntime-web.
#
#   bench/speed_matrix_all.sh [promptTokens] [maxNew] > bench/speed_matrix.jsonl
#
# THREADS is held equal on both sides, which is what isolates the kernel: whatever threading contributes,
# it contributes to stock too, so the ratio is the kernel's. Defaults to 6. THREADS=1 reproduces the
# single-threaded pair in FINDINGS section 5 (0.20 against 5.39 tok/s) but costs hours, because stock has
# to prefill serially for every model.
#
# "Stock" means the npm original. custom/install.sh copies the custom artifact over node_modules, so this
# script does not trust node_modules: it uses the saved <file>.npm originals, and records whether the
# kernel announced itself so a mislabelled run is visible rather than silent.
set -u
cd "$(dirname "$0")/.."
PROMPT=${1:-128}; NEW=${2:-8}
MARK='ort-web-custom: WASM SIMD MatMulNBits kernel active'
DIST=node_modules/onnxruntime-web/dist
STOCK=$(mktemp -d)
for f in ort-wasm-simd-threaded.mjs ort-wasm-simd-threaded.wasm; do
  if [ -f "$DIST/$f.npm" ]; then cp "$DIST/$f.npm" "$STOCK/$f"       # install.sh ran: use the saved original
  else cp "$DIST/$f" "$STOCK/$f"; fi                                  # node_modules is already stock
done
for dir in model model-*/; do
  dir=${dir%/}
  [ -f "$dir/model.onnx" ] && [ -f "$dir/config.json" ] || continue
  for rt in custom stock; do
    [ "$rt" = custom ] && WD=vendor/ort-custom || WD=$STOCK
    out=$(THREADS=${THREADS:-6} WASM_DIR=$WD node bench/speed_matrix.mjs "$dir" "$PROMPT" "$NEW" 2>&1)
    line=$(printf '%s' "$out" | grep '^RESULT ' | head -1 | cut -d' ' -f2-)
    active=false; printf '%s' "$out" | grep -qF "$MARK" && active=true
    if [ -n "$line" ]; then
      # true/false are already JSON booleans, so the two fields splice straight in.
      printf '%s, "label": "%s", "kernelActive": %s}\n' "${line%\}}" "$rt" "$active"
    else
      printf '{\"model\":\"%s\",\"label\":\"%s\",\"error\":true}\n' "$dir" "$rt"
    fi
  done
done
rm -rf "$STOCK"
