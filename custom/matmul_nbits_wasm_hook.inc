// ort-web-custom: the fast path inserted into MatMulNBits<float>::ComputeBUnpacked.
//
// This is a C++ fragment, not a standalone translation unit. custom/apply_patch.py splices it verbatim
// into onnxruntime/contrib_ops/cpu/quantization/matmul_nbits.cc, immediately before
//
//     // TODO(fajin): move B dequant to prepack
//     auto tmp_b_data_ptr = IAllocator::MakeUniquePtr<float>(allocator, SafeInt<size_t>(K_) * N_, true);
//
// so that the K_ * N_ fp32 dequantization buffer is never allocated on the covered paths.
//
// It is kept in its own file, rather than as a string inside the patch script, so that it is reviewable
// as C++ and so that re-basing onto a newer onnxruntime is an ordinary code edit. When upgrading, read
// ComputeBUnpacked<float> in the new release and confirm the identifiers below are still in scope and
// still mean the same thing:
//
//     reorder_idx_data  const int32_t*   g_idx, deprecated; must be absent
//     zero_points       const Tensor*    optional; uint8 packed, or float (which we decline)
//     zero_points_data  const void*      raw pointer to the above
//     column_wise_quant_, nbits_, block_size_   member attributes of the op
//     lda               size_t           helper.Lda(false); we require it to equal K
//     M, N, K           size_t           helper.M/N/K
//     batch_count       size_t           helper.OutputOffsets().size()
//     a_data, b_data, scales_data, y_data, bias, allocator, thread_pool, helper
//
// Guard conditions mirror the branch of the original code we are replacing: that branch handles a null
// or uint8 zero point via MlasDequantizeBlockwise, and requires column-wise quantization and no g_idx.
// Everything else falls through to the untouched original implementation.

// >>> ort-web-custom splice begin (everything above is documentation, not spliced)
#if defined(__wasm_simd128__)
  // WASM has no MLAS QNBit GEMM: onnxruntime/core/mlas/lib/platform.cpp assigns QNBitGemmDispatch for
  // AVX2/AVX512/NEON/RVV/LASX but never for WebAssembly, so MlasIsQNBitGemmAvailable() returns false and
  // Compute() routes here. The code below would then dequantize all of B into a fresh K_ * N_ float
  // buffer (933 MB for Qwen2.5's 151936-wide lm_head) and run SGEMM, on every call. Compute directly
  // from the quantized bytes instead.
  if (reorder_idx_data == nullptr && column_wise_quant_ && lda == K &&
      (zero_points == nullptr || zero_points->IsDataType<uint8_t>()) &&
      wasm_qnbit::Supported(static_cast<int>(nbits_), K, static_cast<size_t>(block_size_))) {
    // B carries no batch dimension for MatMulNBits, so every RightOffset must be zero. Bail out rather
    // than silently read the wrong weights if that ever stops holding.
    bool wasm_b_unbatched = true;
    for (size_t i = 0; i < batch_count; ++i) {
      if (helper.RightOffsets()[i] != 0) {
        wasm_b_unbatched = false;
        break;
      }
    }
    if (wasm_b_unbatched) {
      static std::once_flag logged;
      std::call_once(logged, [] { LOGS_DEFAULT(WARNING) << "ort-web-custom: WASM SIMD MatMulNBits kernel active"; });
      const float* bias_data = bias == nullptr ? nullptr : bias->Data<float>();
      const uint8_t* zp_data = static_cast<const uint8_t*>(zero_points_data);
      const size_t scratch_elems =
          std::max<size_t>(1, wasm_qnbit::ScratchFloats(static_cast<int>(nbits_), M, K));
      auto scratch = IAllocator::MakeUniquePtr<float>(allocator, scratch_elems);
      for (size_t i = 0; i < batch_count; ++i) {
        wasm_qnbit::Gemm(static_cast<int>(nbits_), a_data + helper.LeftOffsets()[i], M, K, N, b_data,
                         scales_data, zp_data, static_cast<size_t>(block_size_), bias_data,
                         y_data + helper.OutputOffsets()[i], scratch.get(),
                         [&](size_t tasks, auto&& fn) {
                           concurrency::ThreadPool::TrySimpleParallelFor(
                               thread_pool, static_cast<std::ptrdiff_t>(tasks),
                               [&](std::ptrdiff_t t) { fn(static_cast<size_t>(t)); });
                         });
      }
      return Status::OK();
    }
  }
#endif
// <<< ort-web-custom splice end
