// Copyright 2026 Aninda Ray (ORCID: 0009-0007-3029-8265)
// SPDX-License-Identifier: Apache-2.0
//
// ort-web-custom: WASM SIMD kernel for com.microsoft.MatMulNBits on the CPU EP.
//
// Replaces ORT's WASM fallback, which dequantizes all of B into a fresh K*N fp32 buffer on every call
// and then runs SGEMM. That fallback is 99.3% of decode time for Qwen2.5 1.5B and causes a ~900 MB heap
// spike (the fp32 scratch for the 151936-wide lm_head). This kernel reads the quantized bytes directly.
//
// Layout, per the com.microsoft.MatMulNBits spec (docs/ContribOperators.md):
//   B           uint8, shape (N, k_blocks, blob_size), blob_size = block_size * bits / 8,
//               k_blocks = ceil(K / block_size). Bit-packed along K within each block; for 4 bits,
//               element 2j is the LOW nibble of byte j and element 2j+1 is the HIGH nibble.
//   scales      T1, shape (N, k_blocks).
//   zero_points optional. Packed uint8, shape (N, ceil(k_blocks * bits / 8)), same bit-packing as B.
//               When absent the implicit zero point is 2^(bits-1): 8 for 4-bit, 128 for 8-bit.
//   dequantized_weight = (quantized_weight - zero_point) * scale
//
// Covers fp32 activations, 4-bit and 8-bit weights, column-wise quantization, with or without a packed
// uint8 zero-point input. Anything else falls through to ORT's original code.
//
// Header-only with no ORT dependencies, so custom/kernel_test.cc and the ORT patch share this source.
#pragma once
#if defined(__wasm_simd128__)
#include <wasm_simd128.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace wasm_qnbit {

// Relaxed SIMD gives a single multiply-add where baseline SIMD needs a multiply and an add, halving the
// arithmetic in the inner loop. It is opt-in because it needs a newer browser, and because the relaxed
// op is permitted (not required) to fuse, so results can differ in the last ulp from the baseline path.
// Enabled by compiling with -mrelaxed-simd; otherwise this compiles to the plain mul+add.
#if defined(__wasm_relaxed_simd__)
#define WASM_QNBIT_FMA(a, b, acc) wasm_f32x4_relaxed_madd((a), (b), (acc))
#define WASM_QNBIT_RELAXED 1
#else
#define WASM_QNBIT_FMA(a, b, acc) wasm_f32x4_add((acc), wasm_f32x4_mul((a), (b)))
#define WASM_QNBIT_RELAXED 0
#endif

// ---------------------------------------------------------------------------------------------------
// Unpacking helpers
// ---------------------------------------------------------------------------------------------------

// Sign-extend 16 int8 lanes into four f32x4 vectors holding lanes 0-3, 4-7, 8-11, 12-15.
// Used for 4-bit, where (q - zp) with q,zp in [0,15] always fits in int8.
inline void I8x16ToF32(v128_t v, v128_t out[4]) {
  const v128_t lo = wasm_i16x8_extend_low_i8x16(v);
  const v128_t hi = wasm_i16x8_extend_high_i8x16(v);
  out[0] = wasm_f32x4_convert_i32x4(wasm_i32x4_extend_low_i16x8(lo));
  out[1] = wasm_f32x4_convert_i32x4(wasm_i32x4_extend_high_i16x8(lo));
  out[2] = wasm_f32x4_convert_i32x4(wasm_i32x4_extend_low_i16x8(hi));
  out[3] = wasm_f32x4_convert_i32x4(wasm_i32x4_extend_high_i16x8(hi));
}

// Widen 16 uint8 lanes to int16, subtract a 16-bit zero point, then convert to four f32x4 vectors.
// Used for 8-bit, where q in [0,255] minus zp in [0,255] needs int16 to avoid wrapping.
inline void U8x16SubToF32(v128_t v, v128_t zp16, v128_t out[4]) {
  const v128_t lo = wasm_i16x8_sub(wasm_u16x8_extend_low_u8x16(v), zp16);
  const v128_t hi = wasm_i16x8_sub(wasm_u16x8_extend_high_u8x16(v), zp16);
  out[0] = wasm_f32x4_convert_i32x4(wasm_i32x4_extend_low_i16x8(lo));
  out[1] = wasm_f32x4_convert_i32x4(wasm_i32x4_extend_high_i16x8(lo));
  out[2] = wasm_f32x4_convert_i32x4(wasm_i32x4_extend_low_i16x8(hi));
  out[3] = wasm_f32x4_convert_i32x4(wasm_i32x4_extend_high_i16x8(hi));
}

inline float HSum(v128_t v) {
  v = wasm_f32x4_add(v, wasm_i32x4_shuffle(v, v, 2, 3, 0, 1));
  v = wasm_f32x4_add(v, wasm_i32x4_shuffle(v, v, 1, 0, 3, 2));
  return wasm_f32x4_extract_lane(v, 0);
}

// Zero point for block b of column n. zp == nullptr means the implicit 2^(bits-1).
// Packed layout matches B: for 4 bits, block b lives in nibble (b & 1) of byte b/2 within the column's
// ceil(k_blocks/2) bytes; for 8 bits, one byte per block.
template <int NBITS>
inline int32_t ZeroPoint(const uint8_t* zp, size_t n, size_t b, size_t zp_stride) {
  if (zp == nullptr) return NBITS == 4 ? 8 : 128;
  if constexpr (NBITS == 4) {
    const uint8_t byte = zp[n * zp_stride + (b >> 1)];
    return (b & 1) ? (byte >> 4) : (byte & 0x0F);
  } else {
    return zp[n * zp_stride + b];
  }
}

// 4-bit blobs hold element 2j in the low nibble and 2j+1 in the high nibble of byte j. Reorder each
// 32-element chunk of A as [16 even elements, 16 odd elements] so both nibble vectors meet contiguous A.
inline void DeinterleaveA(const float* a, float* out, size_t K) {
  for (size_t c = 0; c < K; c += 32) {
    for (size_t j = 0; j < 16; ++j) {
      out[c + j] = a[c + 2 * j];
      out[c + 16 + j] = a[c + 2 * j + 1];
    }
  }
}

// ---------------------------------------------------------------------------------------------------
// Inner kernel
// ---------------------------------------------------------------------------------------------------

// C[m*ldc + n] = sum_k A[m*lda + k] * (q[n,k] - zp[n, k/block]) * scale[n, k/block] + bias[n]
// for m in [0, TM) and n in [n_begin, n_end). For NBITS == 4, A must already be deinterleaved.
//
// The scale is applied once per block rather than once per decoded vector: the block's contribution is
// accumulated unscaled, then folded into the running accumulator with a single multiply. That removes
// 8 multiplies per 32 weights from the inner loop while keeping the arithmetic identical in form to
// ORT's dequantize-then-multiply, so precision does not regress.
template <int NBITS, int TM>
void Tile(const float* A, size_t lda, const uint8_t* B, const float* scales, const uint8_t* zero_points,
          size_t zp_stride, const float* bias, float* C, size_t ldc, size_t K, size_t block_size,
          size_t n_begin, size_t n_end) {
  const size_t k_blocks = K / block_size;
  const size_t blob = block_size * NBITS / 8;
  const v128_t low_mask = wasm_i8x16_splat(0x0F);

  for (size_t n = n_begin; n < n_end; ++n) {
    v128_t acc[TM];
    for (int m = 0; m < TM; ++m) acc[m] = wasm_f32x4_splat(0.0f);
    const uint8_t* bn = B + n * k_blocks * blob;
    const float* sn = scales + n * k_blocks;

    for (size_t b = 0; b < k_blocks; ++b) {
      const int32_t zpv = ZeroPoint<NBITS>(zero_points, n, b, zp_stride);
      const uint8_t* bb = bn + b * blob;
      const size_t k0 = b * block_size;

      v128_t blk[TM];
      for (int m = 0; m < TM; ++m) blk[m] = wasm_f32x4_splat(0.0f);

      if constexpr (NBITS == 4) {
        // q and zp are both in [0, 15], so (q - zp) fits in int8 and we can subtract before widening.
        const v128_t zp8 = wasm_i8x16_splat(static_cast<int8_t>(zpv));
        for (size_t c = 0; c < block_size; c += 32) {
          const v128_t v = wasm_v128_load(bb + c / 2);            // unaligned-safe
          v128_t w[8];
          I8x16ToF32(wasm_i8x16_sub(wasm_v128_and(v, low_mask), zp8), w);      // even elements
          I8x16ToF32(wasm_i8x16_sub(wasm_u8x16_shr(v, 4), zp8), w + 4);        // odd elements
          for (int m = 0; m < TM; ++m) {
            const float* a = A + m * lda + k0 + c;
            v128_t t = blk[m];
            for (int i = 0; i < 8; ++i) t = WASM_QNBIT_FMA(w[i], wasm_v128_load(a + 4 * i), t);
            blk[m] = t;
          }
        }
      } else {
        // q in [0, 255] minus zp in [0, 255] needs int16, so widen first.
        const v128_t zp16 = wasm_i16x8_splat(static_cast<int16_t>(zpv));
        for (size_t c = 0; c < block_size; c += 16) {
          v128_t w[4];
          U8x16SubToF32(wasm_v128_load(bb + c), zp16, w);
          for (int m = 0; m < TM; ++m) {
            const float* a = A + m * lda + k0 + c;
            v128_t t = blk[m];
            for (int i = 0; i < 4; ++i) t = WASM_QNBIT_FMA(w[i], wasm_v128_load(a + 4 * i), t);
            blk[m] = t;
          }
        }
      }

      const v128_t s = wasm_f32x4_splat(sn[b]);
      for (int m = 0; m < TM; ++m) acc[m] = wasm_f32x4_add(acc[m], wasm_f32x4_mul(blk[m], s));
    }

    for (int m = 0; m < TM; ++m) C[m * ldc + n] = HSum(acc[m]) + (bias != nullptr ? bias[n] : 0.0f);
  }
}

template <int NBITS>
inline void TileDispatch(size_t tm, const float* A, size_t lda, const uint8_t* B, const float* scales,
                         const uint8_t* zero_points, size_t zp_stride, const float* bias, float* C,
                         size_t ldc, size_t K, size_t block_size, size_t n0, size_t n1) {
  switch (tm) {
    case 4: Tile<NBITS, 4>(A, lda, B, scales, zero_points, zp_stride, bias, C, ldc, K, block_size, n0, n1); break;
    case 3: Tile<NBITS, 3>(A, lda, B, scales, zero_points, zp_stride, bias, C, ldc, K, block_size, n0, n1); break;
    case 2: Tile<NBITS, 2>(A, lda, B, scales, zero_points, zp_stride, bias, C, ldc, K, block_size, n0, n1); break;
    default: Tile<NBITS, 1>(A, lda, B, scales, zero_points, zp_stride, bias, C, ldc, K, block_size, n0, n1); break;
  }
}

// The 4-bit path consumes A in 32-element chunks; the 8-bit path in 16-element chunks. The spec allows
// any power-of-two block_size >= 16, so block_size 16 with 4-bit weights is legal but not covered here
// and must fall through to ORT's original code.
inline bool Supported(int nbits, size_t K, size_t block_size) {
  if (nbits != 4 && nbits != 8) return false;
  if (block_size == 0 || K == 0 || K % block_size != 0) return false;
  const size_t stride = (nbits == 4) ? 32 : 16;
  return block_size >= stride && block_size % stride == 0;
}

// Bytes of packed zero point per column, matching the spec's (N, ceil(k_blocks * bits / 8)).
inline size_t ZeroPointStride(int nbits, size_t K, size_t block_size) {
  const size_t k_blocks = K / block_size;
  return (k_blocks * static_cast<size_t>(nbits) + 7) / 8;
}

// Scratch floats the caller must provide: the 4-bit path deinterleaves A, the 8-bit path reads A directly.
inline size_t ScratchFloats(int nbits, size_t M, size_t K) {
  return nbits == 4 ? M * K : 0;
}

// ---------------------------------------------------------------------------------------------------
// Entry point
// ---------------------------------------------------------------------------------------------------

// A: [M, K] row-major, C: [M, N] row-major, both with the strides implied by K and N.
// zero_points may be nullptr (implicit 2^(bits-1)). scratch must hold ScratchFloats(nbits, M, K) floats.
// parallel_for(tasks, fn) must call fn(t) for every t in [0, tasks), in any order or concurrently.
template <typename ParallelFor>
void Gemm(int nbits, const float* A, size_t M, size_t K, size_t N, const uint8_t* B, const float* scales,
          const uint8_t* zero_points, size_t block_size, const float* bias, float* C, float* scratch,
          ParallelFor&& parallel_for) {
  const float* a = A;
  if (nbits == 4) {
    for (size_t m = 0; m < M; ++m) DeinterleaveA(A + m * K, scratch + m * K, K);
    a = scratch;
  }
  const size_t zp_stride = ZeroPointStride(nbits, K, block_size);

  // Aim for a few hundred tasks: small enough that thread-pool overhead stays negligible on the
  // 151936-wide lm_head, large enough to balance across cores on a 1536-wide projection.
  size_t cols_per_task = 64;
  if (N > 64 * 512) cols_per_task = ((N / 512) + 15) & ~static_cast<size_t>(15);
  const size_t tasks = (N + cols_per_task - 1) / cols_per_task;

  parallel_for(tasks, [&](size_t t) {
    const size_t n0 = t * cols_per_task;
    if (n0 >= N) return;
    const size_t n1 = std::min(N, n0 + cols_per_task);
    for (size_t m0 = 0; m0 < M; m0 += 4) {
      const size_t tm = std::min<size_t>(4, M - m0);
      if (nbits == 4) {
        TileDispatch<4>(tm, a + m0 * K, K, B, scales, zero_points, zp_stride, bias, C + m0 * N, N, K,
                        block_size, n0, n1);
      } else {
        TileDispatch<8>(tm, a + m0 * K, K, B, scales, zero_points, zp_stride, bias, C + m0 * N, N, K,
                        block_size, n0, n1);
      }
    }
  });
}

}  // namespace wasm_qnbit
#endif  // __wasm_simd128__
