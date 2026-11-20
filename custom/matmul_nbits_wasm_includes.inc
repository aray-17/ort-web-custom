// ort-web-custom: includes added to matmul_nbits.cc, spliced in after
//     #include "core/util/thread_utils.h"
// by custom/apply_patch.py. A C++ fragment, not a standalone translation unit.

// >>> ort-web-custom splice begin (everything above is documentation, not spliced)
#if defined(__wasm_simd128__)
#include <algorithm>
#include <mutex>
#include "core/common/logging/logging.h"
#include "contrib_ops/cpu/quantization/matmul_nbits_wasm_simd.h"  // ort-web-custom
#endif
// <<< ort-web-custom splice end
