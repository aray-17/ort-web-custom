#!/usr/bin/env bash
# Copyright 2026 Aninda Ray (ORCID: 0009-0007-3029-8265)
# SPDX-License-Identifier: Apache-2.0
# Build onnxruntime-web's CPU WASM artifact (ort-wasm-simd-threaded.{mjs,wasm}) from the v1.30.0 C++ source.
#   custom/build_ort_wasm.sh custom              # with the WASM SIMD MatMulNBits kernel (default)
#   custom/build_ort_wasm.sh stock               # unmodified, only to isolate toolchain problems from patch problems
#   custom/build_ort_wasm.sh custom --parallel 2 # extra args are forwarded to build.sh (use on low-RAM machines)
# Output goes to vendor/ort-<mode>/. Set WORK to choose the build location (default: ../ort-build).
#
# The onnxruntime source is the submodule third_party/onnxruntime/src (fetch it once with
# `git submodule update --init third_party/onnxruntime/src`). It is cloned into $WORK/onnxruntime and patched
# there, so the submodule itself is never modified. Set ORT_REPO to build from another clone instead.
set -euo pipefail

MODE=${1:-custom}
shift || true
EXTRA=("$@")
TAG=v1.30.0
# What v1.30.0 is, checked after clone so a mirror cannot silently substitute other code:
#   - the onnxruntime/ source tree, which is identical in upstream and in the mirror;
#   - the whole tree: upstream commit f2c39fe's, or the mirror's (which differs only by its MIRROR.md, a
#     trimmed .gitmodules, and two upstream submodules stored as plain files).
ORT_SRC_TREE=4d6fa476bbec05aedbd15343ba7dd595ab410226
ORT_TREES="6b84a1b42d42b515460b1d502fe6d30b9b2964f8 57e52afe9f1347d2069ee3356f54ad44c3dc9172"
EMSDK_VERSION=${EMSDK_VERSION:-4.0.23}   # --emsdk_version default in build_args.py at v1.30.0
REPO=$(cd "$(dirname "$0")/.." && pwd)
# github.com/microsoft/onnxruntime has returned 404 since about 2026-11-18, with no statement from Microsoft,
# so the default source is this repo's submodule of a mirror. Any clone that carries v1.30.0 also works.
ORT_REPO=${ORT_REPO:-$REPO/third_party/onnxruntime/src}
WORK=${WORK:-$REPO/../ort-build}
ORT="$WORK/onnxruntime"

case "$MODE" in
  custom|stock) ;;
  *) echo "usage: $0 [custom|stock] [extra build.sh args]" >&2; exit 2 ;;
esac

# sha256sum is GNU coreutils; macOS ships shasum. Pick whichever exists.
sha256() {
  if command -v sha256sum >/dev/null 2>&1; then sha256sum "$@"
  else shasum -a 256 "$@"; fi
}

mkdir -p "$WORK"
if [ ! -d "$ORT" ]; then
  if [ "$ORT_REPO" = "$REPO/third_party/onnxruntime/src" ] && [ ! -e "$ORT_REPO/.git" ]; then
    echo "the onnxruntime submodule is not checked out; run:" >&2
    echo "  git submodule update --init third_party/onnxruntime/src" >&2
    echo "or set ORT_REPO to any clone of onnxruntime v1.30.0." >&2
    exit 1
  fi
  if [ -d "$ORT_REPO" ]; then
    # A local clone: take its checked-out commit (a submodule is detached at the pinned one).
    git clone --quiet --no-checkout "$ORT_REPO" "$ORT"
    git -C "$ORT" checkout --quiet --detach "$(git -C "$ORT_REPO" rev-parse HEAD)"
  elif ! git clone --depth 1 --branch "$TAG" "$ORT_REPO" "$ORT"; then
    echo "could not clone onnxruntime $TAG from $ORT_REPO" >&2
    echo "Set ORT_REPO to a mirror or a local clone that has the $TAG tag (docs/CUSTOM_BUILD.md)." >&2
    exit 1
  fi
fi
SRC_TREE=$(git -C "$ORT" rev-parse HEAD:onnxruntime)
ROOT_TREE=$(git -C "$ORT" rev-parse 'HEAD^{tree}')
case " $ORT_TREES " in *" $ROOT_TREE "*) ok=1 ;; *) ok=0 ;; esac
if [ "$SRC_TREE" != "$ORT_SRC_TREE" ] || [ "$ok" != 1 ]; then
  echo "$ORT is not onnxruntime $TAG (tree $ROOT_TREE, onnxruntime/ $SRC_TREE). Refusing to build from" >&2
  echo "unverified source." >&2
  exit 1
fi

# A modern Ninja is required; some machines have an ancient one earlier in PATH (e.g. depot_tools 1.8.x).
if command -v ninja >/dev/null 2>&1; then
  NINJA_VER=$(ninja --version)
  case "$NINJA_VER" in
    1.[0-9].*) echo "warning: ninja $NINJA_VER is too old for the ORT build; put a newer ninja first in PATH" >&2 ;;
  esac
fi

# build.py installs and activates emsdk from ORT's own submodule unconditionally, and points
# CMAKE_TOOLCHAIN_FILE inside it -- an externally installed emsdk on PATH is ignored. So make sure the
# submodule is present and its SDK is unpacked; nothing else here needs to touch emsdk.
git -C "$ORT" submodule update --init --depth 1 cmake/external/emsdk
EMSDK_DIR="$ORT/cmake/external/emsdk"
if [ ! -x "$EMSDK_DIR/upstream/emscripten/emcc" ]; then
  # A truncated download leaves a "Damaged tar archive" loop, so clear partials before retrying.
  rm -rf "$EMSDK_DIR/downloads" "$EMSDK_DIR/upstream"
  "$EMSDK_DIR/emsdk" install "$EMSDK_VERSION"
  "$EMSDK_DIR/emsdk" activate "$EMSDK_VERSION"
fi
echo "emcc: $("$EMSDK_DIR/upstream/emscripten/emcc" --version | head -1)"

cd "$ORT"
if [ "$MODE" = custom ]; then
  # Always start from pristine source. apply_patch.py is a no-op once its marker is present, so without
  # this a rebuild after editing the HOOK would silently keep the previous patch.
  git checkout -- onnxruntime/contrib_ops/cpu/quantization/matmul_nbits.cc
  python3 "$REPO/custom/apply_patch.py" "$ORT"
else
  git checkout -- onnxruntime/contrib_ops/cpu/quantization/matmul_nbits.cc
  rm -f onnxruntime/contrib_ops/cpu/quantization/matmul_nbits_wasm_simd.h
fi

BUILD_DIR="$WORK/build-$MODE"
# Marker to date artifacts against, so a stale file from an earlier run is never picked up.
STAMP="$WORK/.build-stamp-$MODE"
: > "$STAMP"

# Link is memory hungry: roughly 2 GB of RAM per job. Default to something safe for the host unless the
# caller passed their own --parallel. (macOS ships bash 3.2, where "${arr[@]}" on an empty array trips
# `set -u`, hence the +"..." guards.)
PARALLEL_ARGS=(--parallel "${PARALLEL:-4}")
for arg in ${EXTRA[@]+"${EXTRA[@]}"}; do
  if [ "$arg" = "--parallel" ]; then PARALLEL_ARGS=(); fi
done

# ORT only wires ccache into CMAKE_{C,CXX}_COMPILER_LAUNCHER when --use_cache is passed; without it a
# populated ccache directory is completely inert. Editing only the kernel then rebuilds one file.
CACHE_ARGS=()
if command -v ccache >/dev/null 2>&1 && [ "${USE_CCACHE:-1}" = "1" ]; then
  CACHE_ARGS=(--use_cache)
  echo "ccache: $(ccache --version | head -1), dir ${CCACHE_DIR:-$HOME/.ccache}"
fi

# --enable_wasm_api_exception_catching, not --disable_wasm_exception_catching: exception THROWING stays on
# either way (onnxruntime_webassembly.cmake links -s DISABLE_EXCEPTION_THROWING=0), but the try/catch at the
# ORT C API boundary is compiled into api.cc and onnxruntime_c_api.cc only under the api flag. Without it an
# ORT_ENFORCE/ORT_THROW reaching OrtRun aborts the module instead of returning the error string, which is
# not what the npm artifact this replaces does. v1.30.0's own Release web CI passes the api flag
# (.github/workflows/linux-wasm-ci-build-and-test-workflow.yml, azure-pipelines/templates/linux-wasm-ci.yml).
# build_args.py re-derives disable_wasm_exception_catching from it, so unit tests stay off.
# Do NOT add --enable_wasm_relaxed_simd: it renames the artifact to ort-wasm-relaxedsimd-threaded.*, which
# no npm bundle requests, so the install swap would silently stop taking effect.
# __FILE__ (ORT_ENFORCE, abseil/protobuf logging) otherwise bakes the absolute build path into the .wasm --
# several hundred strings naming the builder's home directory. Remap it so the artifact is the same wherever
# it was built. build.py passes no CMAKE_{C,CXX}_FLAGS of its own for wasm, and ORT's cmake only appends.
PREFIX_MAP="-ffile-prefix-map=$(cd "$WORK" && pwd -P)=/ort-build"
set -x
./build.sh --config Release --build_wasm --enable_wasm_simd --enable_wasm_threads \
  --skip_tests --enable_wasm_api_exception_catching \
  --cmake_extra_defines "CMAKE_C_FLAGS=$PREFIX_MAP" "CMAKE_CXX_FLAGS=$PREFIX_MAP" \
  ${PARALLEL_ARGS[@]+"${PARALLEL_ARGS[@]}"} ${CACHE_ARGS[@]+"${CACHE_ARGS[@]}"} \
  --build_dir "$BUILD_DIR" ${EXTRA[@]+"${EXTRA[@]}"}
set +x

OUT="$REPO/vendor/ort-$MODE"
mkdir -p "$OUT"
for f in ort-wasm-simd-threaded.mjs ort-wasm-simd-threaded.wasm; do
  hit=$(find "$BUILD_DIR" -name "$f" -newer "$STAMP" | head -1)
  if [ -z "$hit" ]; then
    echo "missing $f under $BUILD_DIR" >&2
    echo "what was produced:" >&2
    find "$BUILD_DIR" -name 'ort-wasm*' -print >&2
    exit 1
  fi
  cp "$hit" "$OUT/"
done
ls -la "$OUT"
sha256 "$OUT"/*
echo "built $MODE artifact into $OUT"
