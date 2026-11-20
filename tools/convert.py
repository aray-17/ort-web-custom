# Copyright 2026 Aninda Ray (ORCID: 0009-0007-3029-8265)
# SPDX-License-Identifier: Apache-2.0
"""Download a published ONNX export of a small language model and make it fit a browser.

The original target, and still the full rewrite (tie8), is onnx-community/Qwen2.5-1.5B-Instruct
model_q4.onnx. What it changes:
  * The fp32 embedding (151936 x 1536, 933 MB) becomes one 8-bit block-quantized tensor (block 32).
  * The lm_head, which the export builds as Transpose(embedding) -> MatMul (ORT constant-folds it into
    a second 933 MB copy at session init), becomes MatMulNBits over that same 8-bit tensor.
    Embedding and lm_head share storage: GatherBlockQuantized reads it as [V, 48, 32] with quantize_axis=2.
  * lm_head gets accuracy_level=4 so native CPU uses the int8 kernel instead of dequantizing every step.
  * Weights are written as external data (model.onnx + model.onnx_data) so ORT-web can stream them.

Result: 1.79 GB -> 1.15 GB, 100% teacher-forced top-1 agreement with the original (see docs/FINDINGS.md).

Every supported model has a preset that downloads the export and converts it in one step:

  python3 tools/convert.py --model qwen3.5-0.8b     # or llama-3.2-1b, gemma-3-1b, lfm3-1.7b, aion-2.3b, ...
  python3 tools/convert.py --list                   # what each preset does

Each export layout gets the treatment it needs (docs/FINDINGS.md section 9):
  tie8        Qwen2.5 1.5B, Qwen3 1.7B, Llama 3.2 1B and 3B: the full rewrite above.
  embed-only  Qwen2.5 Coder 3B: quantize the embedding; its lm_head is already its own 4-bit tensor.
  keep        Qwen3.5 0.8B Text, Gemma 3, LFM3: already 4-bit throughout; only the rotary tables shrink
              (and a separately stored copy of a tied embedding is shared, where the export has one).
  fp32        Aion 2.3B: a WebGPU export that computes in fp16. Its 4-bit weights stay as they are; the
              activations, scales and KV cache move to fp32, which the WASM CPU kernel needs.
Anything over 1.9 GB of weights is then sharded (tools/shard_external.py), because a browser will not
fetch a single file that large.

Usage:  python tools/convert.py --model <preset>       or the manual form: [--src model_q4.onnx] [--out model]
Needs:  pip install onnx numpy   (RAM peak ~2.5 GB)
"""
import argparse, gc, json, os, shutil, sys, urllib.error, urllib.request
import numpy as np
import onnx
from onnx import helper as h, numpy_helper as nh

HF = "https://huggingface.co/onnx-community/Qwen2.5-1.5B-Instruct/resolve/main"
BLOCK = 32

# repo: the onnx-community export. files: the graphs to download (each with every external-data file that
# shares its name). cache: where they land. out: the converted model directory the workbench lists.
PRESETS = {
    "qwen3.5-0.8b": dict(repo="onnx-community/Qwen3.5-0.8B-Text-ONNX", files=["onnx/model_q4.onnx"],
                         cache="cache/qwen35-0.8b", out="model-qwen3.5-0.8b", mode="keep"),
    "qwen3-1.7b": dict(repo="onnx-community/Qwen3-1.7B-ONNX", files=["onnx/model_q4.onnx"],
                       cache="cache/qwen3-1.7b", out="model-qwen3-1.7b", mode="tie8"),
    "qwen2.5-1.5b": dict(repo="onnx-community/Qwen2.5-1.5B-Instruct", files=["onnx/model_q4.onnx"],
                         cache="cache", out="model", mode="tie8"),
    "qwen2.5-coder-3b": dict(repo="onnx-community/Qwen2.5-Coder-3B-Instruct", files=["onnx/model_q4.onnx"],
                             cache="cache/coder3b", out="model-3b", mode="embed-only"),
    "llama-3.2-1b": dict(repo="onnx-community/Llama-3.2-1B-Instruct-ONNX", files=["onnx/model_q4.onnx"],
                         cache="cache/llama32-1b", out="model-llama-3.2-1b", mode="tie8"),
    "llama-3.2-3b": dict(repo="onnx-community/Llama-3.2-3B-Instruct-ONNX", files=["onnx/model_q4.onnx"],
                         cache="cache/llama32-3b", out="model-llama-3.2-3b", mode="tie8"),
    "gemma-3-270m": dict(repo="onnx-community/gemma-3-270m-it-ONNX", files=["onnx/model_q4.onnx"],
                         cache="cache/gemma3-270m", out="model-gemma-3-270m", mode="keep"),
    "gemma-3-1b": dict(repo="onnx-community/gemma-3-1b-it-ONNX", files=["onnx/model_q4.onnx"],
                       cache="cache/gemma3-1b", out="model-gemma-3-1b", mode="keep"),
    "lfm3-1.7b": dict(repo="onnx-community/LFM3-1.7B-ONNX", files=["onnx/model_q4.onnx"],
                      cache="cache/lfm3-1.7b", out="model-lfm3-1.7b", mode="keep"),
    "aion-2.3b": dict(repo="microsoft/Aion-1.0-Instruct-2.3B-ONNX-WebGPU", files=["model.onnx"],
                      cache="cache/aion-2.3b", out="model-aion-2.3b", mode="fp32"),
}
# Fetched next to each converted model. The chat template is optional (some repos keep it inside
# tokenizer_config.json); bench/native_ref.py checks the engine's chat formats against it.
MODEL_FILES = ("tokenizer.json", "tokenizer_config.json", "config.json")
OPTIONAL_FILES = ("chat_template.jinja",)
SHARD_OVER = 1_900_000_000   # bytes of external data above which a browser fetch fails (FINDINGS.md 6c)


def fetch_export(repo, files, cache):
    """Download each graph plus every external-data file named after it (x.onnx_data, x.onnx_data_1, ...)."""
    with urllib.request.urlopen(f"https://huggingface.co/api/models/{repo}/tree/main?recursive=true") as r:
        listing = [f["path"] for f in json.load(r) if f["type"] == "file"]
    os.makedirs(cache, exist_ok=True)
    for want in files:
        for path in sorted(p for p in listing if p == want or p.startswith((want + "_data", want + ".data"))):
            fetch(f"https://huggingface.co/{repo}/resolve/main/{path}", os.path.join(cache, os.path.basename(path)))
    return [os.path.join(cache, os.path.basename(f)) for f in files]


def fetch(url, dst, optional=False):
    if os.path.exists(dst):
        return
    print(f"downloading {url}")
    tmp = dst + ".part"
    try:
        r = urllib.request.urlopen(url)
    except urllib.error.HTTPError as e:
        if optional and e.code == 404:
            print("  (not in this repo)")
            return
        raise
    with r, open(tmp, "wb") as f:
        total = int(r.headers.get("Content-Length", 0)); done = 0
        while chunk := r.read(1 << 22):
            f.write(chunk); done += len(chunk)
            if total:
                print(f"\r  {done / 2**20:,.0f} / {total / 2**20:,.0f} MB", end="", flush=True)
    print(); os.replace(tmp, dst)


def quant_q8_sym(W, scale_dtype=np.float32):
    """[N, K] float -> uint8 [N, K/BLOCK, BLOCK] with implicit zero point 128, scales [N, K/BLOCK].

    Quantization always runs in fp32 even when the model is fp16, so rounding is decided at full
    precision; only the stored scale is narrowed. The zero-scale floor matters: fp16's smallest normal is
    about 6.1e-5, so the fp32 floor of 1e-8 would flush to zero there and every weight in that block would
    dequantize to 0. Use a floor the target dtype can actually represent.
    """
    N, K = W.shape
    Wb = W.reshape(N, K // BLOCK, BLOCK).astype(np.float32)
    s = np.abs(Wb).max(axis=2) / 127.0
    floor = 6.2e-5 if scale_dtype == np.float16 else 1e-8
    s[s < floor] = floor
    q = np.clip(np.rint(Wb / s[..., None]) + 128, 0, 255).astype(np.uint8)
    return q, s.astype(scale_dtype)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=sorted(PRESETS), help="download and convert a supported model")
    ap.add_argument("--list", action="store_true", help="list the presets and exit")
    ap.add_argument("--src", default="")
    ap.add_argument("--out", default="")
    ap.add_argument("--embed-only", action="store_true",
                    help="only quantize the fp32 embedding, leaving the lm_head alone. Use for exports "
                         "that already ship a quantized lm_head as its own tensor (the onnxruntime-genai "
                         "style, with GroupQueryAttention and a fused qkv_proj), where there is no "
                         "Transpose(embedding) to fold and nothing to tie.")
    ap.add_argument("--hf-repo", default="onnx-community/Qwen2.5-1.5B-Instruct",
                    help="Hugging Face repo to fetch the tokenizer and config from. Change it when "
                         "converting a different model, e.g. onnx-community/Qwen2.5-Coder-3B-Instruct.")
    ap.add_argument("--keep-weights", action="store_true",
                    help="leave every weight as the export ships it, and only trim the rotary cos/sin tables "
                         "and rewrite to model.onnx + model.onnx_data + model.json. For exports that already "
                         "tie a quantized embedding to the lm_head, e.g. onnx-community/Qwen3.5-0.8B-Text-ONNX.")
    ap.add_argument("--fp32", action="store_true",
                    help="as --keep-weights, and also move an fp16-activation export (a WebGPU q4f16 build) to "
                         "fp32 activations, scales and KV cache, leaving the 4-bit weights untouched. The WASM "
                         "CPU kernel is fp32-only.")
    ap.add_argument("--max-positions", type=int, default=32768,
                    help="rows to keep in cos_cache/sin_cache (GroupQueryAttention's rotary tables). Qwen3.5 "
                         "ships 262,144 rows, 64 MB of fp32 that a browser context never reaches. 0 keeps all.")
    ap.add_argument("--f16", action="store_true",
                    help="convert the q4f16 export instead. Needs a WebGPU adapter with shader-f16; the "
                         "custom WASM CPU kernel is fp32-only, so the CPU path keeps the fp32 model.")
    a = ap.parse_args()
    if a.list:
        for name, p in PRESETS.items():
            print(f"{name:18} {p['mode']:10} {p['repo']}  ->  {p['out']}/")
        return
    if a.model:
        return convert_preset(a)
    if not a.src:
        a.src = "cache/model_q4f16.onnx" if a.f16 else "cache/model_q4.onnx"
    if not a.out:
        a.out = "model-f16" if a.f16 else "model"
    src_name = "model_q4f16.onnx" if a.f16 else "model_q4.onnx"
    ftype = np.float16 if a.f16 else np.float32
    os.makedirs(os.path.dirname(a.src) or ".", exist_ok=True); os.makedirs(a.out, exist_ok=True)
    fetch(f"{HF}/onnx/{src_name}", a.src)
    hf = f"https://huggingface.co/{a.hf_repo}/resolve/main"
    for f in MODEL_FILES:
        fetch(f"{hf}/{f}", os.path.join(a.out, f))
    for f in OPTIONAL_FILES:
        fetch(f"{hf}/{f}", os.path.join(a.out, f), optional=True)

    m = onnx.load(a.src); g = m.graph
    if a.keep_weights or a.fp32:
        return keep_weights(m, a)
    emb = next(i for i in g.initializer if i.name == "model.embed_tokens.weight")
    V, K = emb.dims
    if emb.data_type != (onnx.TensorProto.FLOAT16 if a.f16 else onnx.TensorProto.FLOAT):
        sys.exit(f"embedding is data_type {emb.data_type}; --f16 {'set' if a.f16 else 'not set'} does not match {a.src}")
    W = np.frombuffer(emb.raw_data, ftype).reshape(V, K)
    Q = np.empty((V, K // BLOCK, BLOCK), np.uint8); S = np.empty((V, K // BLOCK), ftype)
    for r in range(0, V, 8192):                       # chunked to keep peak memory low
        Q[r:r + 8192], S[r:r + 8192] = quant_q8_sym(W[r:r + 8192], ftype)
    del W; g.initializer.remove(emb); gc.collect()

    # The lm_head is Transpose(embedding) -> MatMul. Identify the MatMul by the tensor it consumes, not by
    # its output name: the q4 export names that output "logits", but the q4f16 export names it
    # "graph_output_cast_0" and appends a Cast to fp32, so matching on the name silently misses it.
    tname = next((n.output[0] for n in g.node
                  if n.op_type == "Transpose" and list(n.input) == ["model.embed_tokens.weight"]), None)
    if tname is None and not a.embed_only:
        sys.exit("no Transpose(model.embed_tokens.weight) found. If this export already ships its own "
                 "quantized lm_head (look for a MatMulNBits producing 'logits', as the onnxruntime-genai "
                 "style exports do), rerun with --embed-only.")

    want = {"gather"} if a.embed_only else {"transpose", "gather", "lm_head"}
    new, seen = [], set()
    for n in g.node:
        if tname is not None and n.op_type == "Transpose" and list(n.input) == ["model.embed_tokens.weight"]:
            seen.add("transpose"); continue
        if n.op_type == "Gather" and n.input[0] == "model.embed_tokens.weight":
            new += [h.make_node("GatherBlockQuantized", ["tied_q8", n.input[1], "embed_scales"], ["/embed_q/out4d"],
                                name="/model/embed_tokens/GatherQ8", domain="com.microsoft",
                                gather_axis=0, quantize_axis=2, block_size=BLOCK, bits=8),
                    h.make_node("Reshape", ["/embed_q/out4d", "embed_reshape"], list(n.output), name="/model/embed_tokens/Reshape")]
            seen.add("gather"); continue
        if tname is not None and n.op_type == "MatMul" and len(n.input) > 1 and n.input[1] == tname:
            new.append(h.make_node("MatMulNBits", [n.input[0], "tied_q8", "lm_head_scales"], list(n.output),
                                   name="/lm_head/MatMulNBits", domain="com.microsoft",
                                   K=K, N=V, bits=8, block_size=BLOCK, accuracy_level=4))
            seen.add("lm_head"); continue
        new.append(n)
    if seen != want:
        sys.exit(f"unexpected graph layout, matched {seen}, expected {want}")
    del g.node[:]; g.node.extend(new)
    if tname is not None:
        for v in [v for v in g.value_info if v.name == tname]:
            g.value_info.remove(v)
    added = [nh.from_array(Q, "tied_q8"), nh.from_array(S[..., None], "embed_scales"),
             nh.from_array(np.array([0, 0, K], np.int64), "embed_reshape")]
    if not a.embed_only:
        # Only the tied layout needs a second view of the same scales for the lm_head.
        added.insert(2, nh.from_array(S.reshape(-1), "lm_head_scales"))
    g.initializer.extend(added)
    del Q, S; gc.collect()
    if not any(o.domain == "com.microsoft" for o in m.opset_import):
        m.opset_import.append(h.make_opsetid("com.microsoft", 1))
    save(m, a)


def trim_rotary(g, max_positions):
    """Cut GroupQueryAttention's cos_cache/sin_cache to max_positions rows. Returns bytes saved.

    GQA indexes these tables by absolute position, so the only constraint is that no position reaches the
    end: the engine's maxContext (4,096 by default) has to stay below max_positions. Models with sliding
    and global attention layers (Gemma 3, LFM3) carry a pair per kind (cos_cache_local, cos_cache_global).
    """
    saved = 0
    for init in g.initializer:
        if init.name.startswith(("cos_cache", "sin_cache")) and max_positions and init.dims[0] > max_positions:
            arr = nh.to_array(init)
            saved += arr.nbytes
            new = nh.from_array(np.ascontiguousarray(arr[:max_positions]), init.name)
            saved -= new.ByteSize()
            init.CopyFrom(new)
    return saved


def gather_in_matmul_layout(g, q3, scales, zp, ids, out, prefix, bits=4, block=32):
    """Nodes that look rows up in a 4-bit tensor stored in MatMulNBits' [N, K/block, blob] layout.

    Lets an embedding and a tied lm_head share one initializer. The alternative -- store the lookup's
    [N, K/2] layout and Reshape it for the lm_head -- costs a full second copy, because ORT constant-folds
    the Reshape at session creation (measured: +250 MB at Qwen3.5 2B). MatMulNBits' PrePack rejects any
    other B shape, so the lookup is the side that adapts: quantize_axis=2 makes each block a row, which
    wants scales as [N, K/block, 1].

    Zero points are the awkward part. With one block per row, the CPU kernel wants them one per byte while
    the WebGPU kernel reinterprets 4-bit zero points as packed and doubles their last dimension, so no
    tensor satisfies both. So the lookup runs without zero points -- both kernels then use the default
    2^(bits-1) -- and a gathered per-block correction restores the real ones exactly:
        (q - zp) * s  =  (q - 2^(bits-1)) * s  +  (2^(bits-1) - zp) * s
    """
    inits = {i.name: i for i in g.initializer}
    V, nb, _ = inits[q3].dims
    s = nh.to_array(inits[scales]).reshape(V, nb).astype(np.float32)
    g.initializer.append(nh.from_array(s.reshape(V, nb, 1), f"{scales}_gather"))
    g.initializer.append(nh.from_array(np.array([0, 0, -1], np.int64), f"{prefix}/flat_shape"))
    extra = s.nbytes
    blocks = f"{prefix}/blocks"
    nodes = [h.make_node("GatherBlockQuantized", [q3, ids, f"{scales}_gather"], [blocks], name=f"{prefix}/Gather_Quant",
                         domain="com.microsoft", gather_axis=0, quantize_axis=2, block_size=block, bits=bits)]
    if zp:
        z = nh.to_array(inits[zp]).reshape(V, -1)
        z = np.stack([z & 0x0F, z >> 4], axis=2).reshape(V, -1)[:, :nb].astype(np.float32)
        corr = ((float(1 << (bits - 1)) - z) * s).reshape(V, nb, 1).astype(np.float32)
        g.initializer.append(nh.from_array(corr, f"{zp}_correction"))
        extra += corr.nbytes
        nodes += [h.make_node("Gather", [f"{zp}_correction", ids], [f"{prefix}/correction"], axis=0,
                              name=f"{prefix}/GatherCorrection"),
                  h.make_node("Add", [blocks, f"{prefix}/correction"], [f"{prefix}/blocks_zp"], name=f"{prefix}/AddCorrection")]
        blocks = f"{prefix}/blocks_zp"
    nodes.append(h.make_node("Reshape", [blocks, f"{prefix}/flat_shape"], [out], name=f"{prefix}/Reshape"))
    return nodes, extra


def unfold_tied_reshape(g):
    """The Qwen3.5 Text export's tie: GatherBlockQuantized(E) for the lookup, MatMulNBits(Reshape(E)) for
    the lm_head. Store E in the lm_head's layout instead and read it in place. Returns bytes saved."""
    r = next((n for n in g.node if n.op_type == "Reshape" and any(
        c.op_type == "MatMulNBits" and c.input[1] == n.output[0] for c in g.node)), None)
    if r is None:
        return 0
    inits = {i.name: i for i in g.initializer}
    gq = next((n for n in g.node if n.op_type == "GatherBlockQuantized" and n.input[0] == r.input[0]), None)
    if gq is None or r.input[0] not in inits:
        return 0
    lm = next(c for c in g.node if c.op_type == "MatMulNBits" and c.input[1] == r.output[0])
    shape = [int(x) for x in nh.to_array(inits[r.input[1]])]
    flat = inits[r.input[0]]
    q3 = nh.from_array(nh.to_array(flat).reshape(shape), r.output[0])
    g.initializer.remove(flat); g.initializer.remove(inits[r.input[1]]); g.initializer.append(q3)
    zp = gq.input[3] if len(gq.input) > 3 else ""
    nodes, extra = gather_in_matmul_layout(g, r.output[0], gq.input[2], zp, gq.input[1], gq.output[0],
                                           "/model/embed_tokens", bits=next(x.i for x in gq.attribute if x.name == "bits"),
                                           block=next(x.i for x in gq.attribute if x.name == "block_size"))
    k = list(g.node).index(gq)
    g.node.remove(gq); g.node.remove(r)
    for j, n in enumerate(nodes):
        g.node.insert(k + j, n)
    lm.input[1] = r.output[0]
    return q3.ByteSize() - extra


def widen_fp16(m):
    """Move an fp16-activation graph to fp32, leaving quantized weights as they are. Returns the number of
    initializers widened.

    WebGPU exports (onnxruntime-genai's q4f16, e.g. Aion's) compute in fp16 end to end: fp16 scales on
    every MatMulNBits, fp16 norms and rotary tables, an fp16 KV cache and fp16 logits. On the WASM CPU
    path that misses the custom kernel, which is fp32-only, and fp16 arithmetic on a CPU is emulated
    anyway. Every fp16 initializer widens, Cast(to=fp16) becomes Cast(to=fp32), and every fp16 type
    annotation, Constant and ConstantOfShape follows. The 4-bit weights are untouched, so the model grows
    only by its scales (about 1/16 of the weight bytes).
    """
    F16, F32 = onnx.TensorProto.FLOAT16, onnx.TensorProto.FLOAT
    g, n = m.graph, 0
    for i, init in enumerate(list(g.initializer)):
        if init.data_type == F16:
            g.initializer[i].CopyFrom(nh.from_array(nh.to_array(init).astype(np.float32), init.name)); n += 1

    def walk(graph):
        for vi in list(graph.input) + list(graph.output) + list(graph.value_info):
            if vi.type.tensor_type.elem_type == F16:
                vi.type.tensor_type.elem_type = F32
        for node in graph.node:
            for att in node.attribute:
                if att.name in ("to", "dtype") and att.type == onnx.AttributeProto.INT and att.i == F16:
                    att.i = F32
                if att.type == onnx.AttributeProto.TENSOR and att.t.data_type == F16:
                    att.t.CopyFrom(nh.from_array(nh.to_array(att.t).astype(np.float32), att.t.name))
                if att.type == onnx.AttributeProto.GRAPH:
                    walk(att.g)
                for sub in att.graphs:
                    walk(sub)
    walk(g)
    return n


def share_tied_copy(g):
    """Some exports of tied-embedding models (Gemma 3) store the 4-bit embedding twice: once for the
    lookup (GatherBlockQuantized over [V, K/2]) and once for the lm_head (MatMulNBits over
    [V, K/block, block/2]). When the two hold the same bytes, keep the lm_head's copy and have the lookup
    read it in place, as gather_in_matmul_layout does for the Qwen3.5 tie. Returns bytes saved."""
    inits = {i.name: i for i in g.initializer}
    gq = next((n for n in g.node if n.op_type == "GatherBlockQuantized" and n.input[0] in inits), None)
    if gq is None:
        return 0
    E = inits[gq.input[0]]
    for lm in (n for n in g.node if n.op_type == "MatMulNBits" and n.input[1] in inits):
        B = inits[lm.input[1]]
        if B.dims[0] != E.dims[0] or B.data_type != E.data_type:
            continue
        b, e = nh.to_array(B), nh.to_array(E)
        if b.size != e.size or not np.array_equal(b.reshape(-1), e.reshape(-1)):
            continue
        same = lambda i, j: (len(gq.input) > i and len(lm.input) > j and gq.input[i] in inits and lm.input[j] in inits
                             and np.array_equal(nh.to_array(inits[gq.input[i]]).reshape(-1), nh.to_array(inits[lm.input[j]]).reshape(-1)))
        if not same(2, 2) or (len(gq.input) > 3) != (len(lm.input) > 3) or (len(gq.input) > 3 and not same(3, 3)):
            continue
        attrs = {x.name: x.i for x in gq.attribute}
        nodes, extra = gather_in_matmul_layout(g, lm.input[1], lm.input[2], lm.input[3] if len(lm.input) > 3 else "",
                                               gq.input[1], gq.output[0], "/model/embed_tokens",
                                               bits=attrs.get("bits", 4), block=attrs.get("block_size", 32))
        k = list(g.node).index(gq)
        g.node.remove(gq)
        for j, node in enumerate(nodes):
            g.node.insert(k + j, node)
        users = {x for n in g.node for x in n.input}
        freed = 0
        for name in gq.input[2:] + gq.input[:1]:
            if name in inits and name not in users:
                freed += len(inits[name].raw_data) or nh.to_array(inits[name]).nbytes
                g.initializer.remove(inits[name])
        return freed - extra
    return 0


def keep_weights(m, a):
    g = m.graph
    if getattr(a, "fp32", False):
        print(f"fp16 activations moved to fp32 ({widen_fp16(m)} initializers widened)")
    shared = share_tied_copy(g)
    if shared:
        print(f"the embedding lookup reads the lm_head's copy of the tied weights ({shared / 2**20:.0f} MB saved)")
    untied = unfold_tied_reshape(g)
    if untied:
        print(f"lm_head reads the embedding in place instead of through a folded Reshape ({untied / 2**20:.0f} MB saved)")
    saved = trim_rotary(g, a.max_positions)
    print(f"rotary tables trimmed to {a.max_positions} rows ({saved / 2**20:.0f} MB saved)" if saved
          else "no rotary tables to trim")
    save(m, a)


def convert_preset(a):
    p = PRESETS[a.model]
    a.out = a.out or p["out"]; a.hf_repo = p["repo"]
    os.makedirs(a.out, exist_ok=True)
    srcs = fetch_export(p["repo"], p["files"], p["cache"])
    for f in MODEL_FILES:
        fetch(f"https://huggingface.co/{p['repo']}/resolve/main/{f}", os.path.join(a.out, f))
    for f in OPTIONAL_FILES:
        fetch(f"https://huggingface.co/{p['repo']}/resolve/main/{f}", os.path.join(a.out, f), optional=True)
    # Each preset is one of the manual form's code paths.
    argv = [sys.argv[0], "--src", srcs[0], "--out", a.out, "--hf-repo", p["repo"],
            "--max-positions", str(a.max_positions)]
    argv += {"tie8": [], "embed-only": ["--embed-only"], "keep": ["--keep-weights"], "fp32": ["--fp32"]}[p["mode"]]
    sys.argv = argv; main()
    shard_if_large(a.out)


def shard_if_large(out):
    data = os.path.join(out, "model.onnx_data")
    if os.path.exists(data) and os.path.getsize(data) > SHARD_OVER:
        import subprocess
        subprocess.run([sys.executable, os.path.join(os.path.dirname(os.path.abspath(__file__)), "shard_external.py"),
                        out], check=True)
        # The shards are a byte-for-byte rewrite of this file and model.json now lists only them; a preset
        # rerun regenerates it, so do not leave gigabytes of unused weights next to the model.
        os.remove(data)
        print(f"removed the unsharded {data}")


def save(m, a):
    # onnx appends external data to an existing file rather than replacing it, so a rerun into the same
    # directory would leave a model.onnx_data twice the size with the first copy's offsets still valid.
    data_path = os.path.join(a.out, "model.onnx_data")
    if os.path.exists(data_path):
        os.remove(data_path)
    onnx.save(m, os.path.join(a.out, "model.onnx"), save_as_external_data=True, all_tensors_to_one_file=True,
              location="model.onnx_data", size_threshold=1024)
    size = os.path.getsize(os.path.join(a.out, "model.onnx_data"))
    # A manifest of the weight files, always, so the browser worker never has to probe for one and get a
    # 404 in the console. tools/shard_external.py rewrites it when the data is split across files.
    with open(os.path.join(a.out, "model.json"), "w") as f:
        json.dump({"externalData": ["model.onnx_data"], "bytes": [size], "total": size}, f, indent=2)
    print(f"wrote {a.out}/model.onnx + model.onnx_data ({size / 2**30:.2f} GB) and model.json")


if __name__ == "__main__":
    main()
