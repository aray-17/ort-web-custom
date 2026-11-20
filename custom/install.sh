#!/usr/bin/env bash
# Make onnxruntime-web load a locally built CPU WASM artifact. Both ort.node.min.mjs (Node) and
# ort.wasm.min.mjs (browsers) request dist/ort-wasm-simd-threaded.{mjs,wasm} by that exact literal name,
# so swapping those two files is enough. The WebGPU bundles load *.jspi.* / *.asyncify.* and are untouched.
#   custom/install.sh vendor/ort-custom   # install a build
#   custom/install.sh restore             # put the npm originals back
#   custom/install.sh status              # show what is currently installed
set -euo pipefail

REPO=$(cd "$(dirname "$0")/.." && pwd)
DIST="$REPO/node_modules/onnxruntime-web/dist"
FILES=(ort-wasm-simd-threaded.mjs ort-wasm-simd-threaded.wasm)

sha256() {
  if command -v sha256sum >/dev/null 2>&1; then sha256sum "$@"
  else shasum -a 256 "$@"; fi
}

[ -d "$DIST" ] || { echo "$DIST not found; run npm install first" >&2; exit 1; }

case "${1:-}" in
  status)
    for f in "${FILES[@]}"; do
      if [ -f "$DIST/$f.npm" ]; then echo "$f: CUSTOM installed (npm original saved as $f.npm)"
      else echo "$f: npm original"; fi
    done
    sha256 "$DIST"/ort-wasm-simd-threaded.mjs "$DIST"/ort-wasm-simd-threaded.wasm
    exit 0
    ;;
  restore)
    restored=0
    for f in "${FILES[@]}"; do
      if [ -f "$DIST/$f.npm" ]; then
        mv "$DIST/$f.npm" "$DIST/$f"
        restored=1
      fi
    done
    if [ "$restored" = 1 ]; then echo "restored npm artifacts"
    else echo "nothing to restore; npm originals are already in place"; fi
    exit 0
    ;;
esac

SRC_ARG=${1:-vendor/ort-custom}
case "$SRC_ARG" in
  /*) SRC="$SRC_ARG" ;;
  *)  SRC="$REPO/$SRC_ARG" ;;
esac
for f in "${FILES[@]}"; do
  [ -f "$SRC/$f" ] || { echo "$SRC/$f not found; build it first with custom/build_ort_wasm.sh" >&2; exit 1; }
done

# The glue .mjs and the .wasm must come from the SAME build: mixing them fails at instantiation with
# missing imports. Back up the npm originals once, and never overwrite a backup with an already-custom file.
for f in "${FILES[@]}"; do
  [ -f "$DIST/$f.npm" ] || cp "$DIST/$f" "$DIST/$f.npm"
  cp "$SRC/$f" "$DIST/$f"
done
echo "installed from $SRC"
sha256 "$DIST"/ort-wasm-simd-threaded.mjs "$DIST"/ort-wasm-simd-threaded.wasm
