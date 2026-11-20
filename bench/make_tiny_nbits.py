"""Write a minimal com.microsoft.MatMulNBits model, and a numpy reference for its output.

Used to prove that a freshly built ort-wasm artifact (a) loads, (b) actually routes MatMulNBits through
the custom kernel, and (c) computes the right numbers -- without needing the 1.15 GB converted model.

Usage: python3 bench/make_tiny_nbits.py [--out bench/tiny_nbits.onnx] [--bits 4] [--zero-points]
Writes next to this script by default, which is where bench/kernel_active.mjs looks, so the same command
works from the repo and from a packaged bundle (where both scripts sit in tools/).
Writes the model plus a .json holding the input and the expected output.
"""

import argparse
import json
import os

import numpy as np
import onnx
from onnx import TensorProto, helper as h, numpy_helper as nh

ap = argparse.ArgumentParser()
ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "tiny_nbits.onnx"),
                help="default: next to this script, where bench/kernel_active.mjs looks")
ap.add_argument("--bits", type=int, default=4, choices=[4, 8])
ap.add_argument("--k", type=int, default=256)
ap.add_argument("--n", type=int, default=128)
ap.add_argument("--m", type=int, default=1)
ap.add_argument("--block", type=int, default=32)
ap.add_argument("--zero-points", action="store_true", help="emit a packed uint8 zero_points input")
ap.add_argument("--f16", action="store_true", help="fp16 activations/scales (T1=float16)")
ap.add_argument("--op", default="matmulnbits", choices=["matmulnbits", "gatherblockquantized"],
                help="which contrib op to emit a micro-model for")
a = ap.parse_args()

K, N, M, BS, BITS = a.k, a.n, a.m, a.block, a.bits
FT = np.float16 if a.f16 else np.float32
TP = TensorProto.FLOAT16 if a.f16 else TensorProto.FLOAT
kb = K // BS
blob = BS * BITS // 8
rng = np.random.default_rng(7)

B = rng.integers(0, 256, size=(N, kb, blob), dtype=np.uint8)
scales = (0.001 + rng.random((N, kb)) * 0.02).astype(FT)
zp_stride = (kb * BITS + 7) // 8
ZP = rng.integers(0, 256, size=(N, zp_stride), dtype=np.uint8) if a.zero_points else None
A = (rng.random((M, K), dtype=np.float32) * 2 - 1).astype(FT)


def dequant(n, k):
    """Spec layout: B is (N, k_blocks, blob), bit-packed along K, low nibble first."""
    b, j = divmod(k, BS)
    if BITS == 4:
        q = (int(B[n, b, j >> 1]) >> ((j & 1) * 4)) & 0x0F
    else:
        q = int(B[n, b, j])
    if ZP is None:
        zp = 1 << (BITS - 1)
    elif BITS == 4:
        byte = int(ZP[n, b >> 1])
        zp = (byte >> 4) if (b & 1) else (byte & 0x0F)
    else:
        zp = int(ZP[n, b])
    return (q - zp) * float(scales[n, b])


W = np.empty((N, K), np.float64)
for n in range(N):
    for k in range(K):
        W[n, k] = dequant(n, k)
Y = (A.astype(np.float64) @ W.T).astype(np.float32)   # overwritten for the gather op below

if a.op == "gatherblockquantized":
    # Same bytes, read as [N, kb, BS] with quantize_axis=2 -- the embedding half of the tied-tensor layout.
    idx = rng.integers(0, N, size=(M,), dtype=np.int64)
    node = h.make_node("GatherBlockQuantized", ["B_q", "idx", "G_scales"], ["Y"],
                       name="/tiny/GatherBlockQuantized", domain="com.microsoft",
                       gather_axis=0, quantize_axis=2, block_size=BS, bits=BITS)
    init = [nh.from_array(B, "B_q"), nh.from_array(scales[..., None], "G_scales")]
    graph = h.make_graph(
        [node], "tiny_gbq",
        [h.make_tensor_value_info("idx", TensorProto.INT64, [M])],
        [h.make_tensor_value_info("Y", TP, [M, kb, BS])],
        initializer=init,
    )
    Y = np.stack([W[i].reshape(kb, BS) for i in idx]).astype(np.float32)
    meta_input = idx.tolist()
else:
    inputs = ["A", "B_q", "B_scales"] + (["B_zp"] if ZP is not None else [])
    node = h.make_node("MatMulNBits", inputs, ["Y"], name="/tiny/MatMulNBits", domain="com.microsoft",
                       K=K, N=N, bits=BITS, block_size=BS)
    init = [nh.from_array(B, "B_q"), nh.from_array(scales.reshape(-1), "B_scales")]
    if ZP is not None:
        init.append(nh.from_array(ZP.reshape(-1), "B_zp"))
    graph = h.make_graph(
        [node], "tiny_nbits",
        [h.make_tensor_value_info("A", TP, [M, K])],
        [h.make_tensor_value_info("Y", TP, [M, N])],
        initializer=init,
    )
    meta_input = A.reshape(-1).astype(np.float32).tolist()
model = h.make_model(graph, opset_imports=[h.make_opsetid("", 17), h.make_opsetid("com.microsoft", 1)])
model.ir_version = 10
onnx.save(model, a.out)

meta = {
    "bits": BITS, "K": K, "N": N, "M": M, "block_size": BS, "op": a.op, "f16": bool(a.f16),
    "zero_points": ZP is not None,
    "input": meta_input,
    "expected": Y.reshape(-1).tolist(),
}
with open(a.out.replace(".onnx", ".json"), "w") as f:
    json.dump(meta, f)
print(f"wrote {a.out} ({a.op}, {BITS}-bit, {'fp16' if a.f16 else 'fp32'}, K={K} N={N} block={BS}, zp={ZP is not None}) "
      f"and {a.out.replace('.onnx', '.json')}")
