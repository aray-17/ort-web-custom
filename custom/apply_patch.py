# Copyright 2026 Aninda Ray (ORCID: 0009-0007-3029-8265)
# SPDX-License-Identifier: Apache-2.0
"""Apply the ort-web-custom change to an onnxruntime checkout (developed against v1.30.0).

The C++ lives in real files, not in strings here, so it can be reviewed as C++ and re-based onto a newer
onnxruntime as an ordinary code edit:

    custom/matmul_nbits_wasm_simd.h         the kernel (header-only, no ORT dependencies)
    custom/matmul_nbits_wasm_hook.inc       the fast path spliced into ComputeBUnpacked<float>
    custom/matmul_nbits_wasm_includes.inc   the includes spliced in near the top

Use custom/make_patch.sh to turn an applied change into a reviewable git .patch.

Adds matmul_nbits_wasm_simd.h next to matmul_nbits.cc and inserts a WASM-only fast path at the top of
MatMulNBits<float>::ComputeBUnpacked, right before the per-call fp32 dequantization buffer is allocated.
Anchors are asserted, so a mismatched ORT version fails loudly instead of patching the wrong place.
Re-running is a no-op apart from refreshing the header.

Usage: python3 custom/apply_patch.py <path-to-onnxruntime-checkout>
"""
import pathlib
import sys

root = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else ".")
here = pathlib.Path(__file__).resolve().parent


def splice(name):
    """Return only the code between the splice markers, so each .inc can document itself without
    that documentation ending up inside onnxruntime's source."""
    text = (here / name).read_text()
    begin = text.index("// >>> ort-web-custom splice begin")
    begin = text.index("\n", begin) + 1
    end = text.index("// <<< ort-web-custom splice end")
    return text[begin:end]


INCLUDES = splice("matmul_nbits_wasm_includes.inc")
HOOK = splice("matmul_nbits_wasm_hook.inc") + "\n"


qdir = root / "onnxruntime" / "contrib_ops" / "cpu" / "quantization"
src = qdir / "matmul_nbits.cc"
if not src.exists():
    sys.exit(f"{src} not found; pass the onnxruntime checkout root")
(qdir / "matmul_nbits_wasm_simd.h").write_text((here / "matmul_nbits_wasm_simd.h").read_text())
s = src.read_text()
if "ort-web-custom" in s:
    print("already patched (header refreshed)")
    sys.exit(0)

inc_anchor = '#include "core/util/thread_utils.h"\n'
fn_anchor = "Status MatMulNBits<float>::ComputeBUnpacked("
hook_anchor = "  // TODO(fajin): move B dequant to prepack\n"
for anchor in (inc_anchor, fn_anchor):
    if s.count(anchor) != 1:
        sys.exit(f"anchor found {s.count(anchor)} times, expected 1: {anchor.strip()!r}; check the ORT version")
s = s.replace(inc_anchor, inc_anchor + INCLUDES, 1)
fn = s.index(fn_anchor)
pos = s.index(hook_anchor, fn)
if pos - fn > 2500:
    sys.exit("hook anchor is too far from ComputeBUnpacked<float>; the function changed, patch by hand")
# Every identifier the hook reads must already be bound at the insertion point.
for local in ("batch_count", "lda", "reorder_idx_data", "y_data", "scales_data", "zero_points_data",
              "a_data", "b_data"):
    if local not in s[fn:pos]:
        sys.exit(f"local variable {local} not found in ComputeBUnpacked<float>; patch by hand")
src.write_text(s[:pos] + HOOK + s[pos:])
print(f"patched {src}")
