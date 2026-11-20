// Standalone harness for matmul_nbits_wasm_simd.h, no ORT involved. Built in docs/CUSTOM_BUILD.md step 2.
#include <emscripten/emscripten.h>

#include <vector>

#include "matmul_nbits_wasm_simd.h"

// zero_points may be null (implicit 2^(bits-1)). scratch must hold ScratchFloats(nbits, M, K) floats.
extern "C" EMSCRIPTEN_KEEPALIVE void run(int nbits, const float* A, int M, int K, int N, const uint8_t* B,
                                         const float* scales, const uint8_t* zero_points, int block_size,
                                         const float* bias, float* C, float* scratch) {
  wasm_qnbit::Gemm(nbits, A, static_cast<size_t>(M), static_cast<size_t>(K), static_cast<size_t>(N), B, scales,
                   zero_points, static_cast<size_t>(block_size), bias, C, scratch,
                   [](size_t tasks, auto&& fn) { for (size_t t = 0; t < tasks; ++t) fn(t); });
}

// Exposed so the JS driver sizes its scratch buffer from the same source of truth as the kernel.
extern "C" EMSCRIPTEN_KEEPALIVE int scratch_floats(int nbits, int M, int K) {
  return static_cast<int>(wasm_qnbit::ScratchFloats(nbits, static_cast<size_t>(M), static_cast<size_t>(K)));
}

extern "C" EMSCRIPTEN_KEEPALIVE int supported(int nbits, int K, int block_size) {
  return wasm_qnbit::Supported(nbits, static_cast<size_t>(K), static_cast<size_t>(block_size)) ? 1 : 0;
}

extern "C" EMSCRIPTEN_KEEPALIVE int zp_stride(int nbits, int K, int block_size) {
  return static_cast<int>(
      wasm_qnbit::ZeroPointStride(nbits, static_cast<size_t>(K), static_cast<size_t>(block_size)));
}
