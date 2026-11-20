"""Check a converted model against the original with native onnxruntime.

1. Builds an exact reference from the original model_q4.onnx that fits in ~2.5 GB RAM: weights moved to
   external data, and the lm_head Transpose replaced by a pre-transposed fp32 tensor written through
   np.memmap, so ORT neither constant-folds a second copy nor needs it all resident.
   (Loading the original directly is OOM-killed on a 4 GB machine.)
2. Greedy-decodes 32 tokens with both models and reports how many match.
3. Teacher-forces the reference sequence through both and reports top-1 agreement and mean KL.

Usage: python tools/verify.py [--src cache/model_q4.onnx] [--model model] [--work cache/ref_exact]
Needs: pip install onnx onnxruntime numpy tokenizers   (~3 GB free disk for the reference variant)
"""
import argparse, json, os
import numpy as np, onnx, onnxruntime as ort
from onnx import TensorProto
from tokenizers import Tokenizer

L, KVH, HD = 28, 2, 128


def build_exact(src, work):
    out = os.path.join(work, "model.onnx")
    if os.path.exists(out):
        return out
    os.makedirs(work, exist_ok=True)
    onnx.save(onnx.load(src), out, save_as_external_data=True, all_tensors_to_one_file=True,
              location="model.onnx_data", size_threshold=1024)
    m = onnx.load(out, load_external_data=False); g = m.graph
    emb = next(i for i in g.initializer if i.name == "model.embed_tokens.weight")
    ed = {e.key: e.value for e in emb.external_data}; V, K = emb.dims
    data = os.path.join(work, "model.onnx_data")
    src_mm = np.memmap(data, np.float32, "r", offset=int(ed["offset"]), shape=(V, K))
    off = os.path.getsize(data); pad = (-off) % 4096
    with open(data, "ab") as f:
        f.write(b"\0" * pad); off += pad
        for c in range(0, K, 64):
            f.write(np.ascontiguousarray(src_mm[:, c:c + 64].T).tobytes())
    t = TensorProto(name="model.embed_tokens.weight_transposed", data_type=TensorProto.FLOAT, dims=[K, V],
                    data_location=TensorProto.EXTERNAL)
    for k, v in (("location", "model.onnx_data"), ("offset", str(off)), ("length", str(V * K * 4))):
        e = t.external_data.add(); e.key, e.value = k, v
    g.initializer.append(t)
    keep = [n for n in g.node if not (n.op_type == "Transpose" and list(n.input) == ["model.embed_tokens.weight"])]
    del g.node[:]; g.node.extend(keep)
    for v in [v for v in g.value_info if v.name == "model.embed_tokens.weight_transposed"]:
        g.value_info.remove(v)
    onnx.save(m, out)
    return out


def session(path):
    so = ort.SessionOptions(); so.intra_op_num_threads = 1
    return ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])


def empty_past():
    return {f"past_key_values.{i}.{k}": np.zeros((1, KVH, 0, HD), np.float32) for i in range(L) for k in ("key", "value")}


def greedy(s, ids, n=32):
    past, cur, pos, out = empty_past(), ids, 0, []
    for _ in range(n):
        tot = pos + len(cur)
        r = s.run(None, {"input_ids": np.array([cur], np.int64), "attention_mask": np.ones((1, tot), np.int64),
                         "position_ids": np.arange(pos, tot, dtype=np.int64)[None], **past})
        past = {f"past_key_values.{i}.{k}": r[1 + 2 * i + (k == "value")] for i in range(L) for k in ("key", "value")}
        nxt = int(r[0][0, -1].argmax()); out.append(nxt); pos, cur = tot, [nxt]
        if nxt in (151643, 151645):
            break
    return out


def forced(s, seq, P):
    r = s.run(["logits"], {"input_ids": np.array([seq], np.int64), "attention_mask": np.ones((1, len(seq)), np.int64),
                           "position_ids": np.arange(len(seq), dtype=np.int64)[None], **empty_past()})
    return r[0][0, P - 1:-1]


def logsoftmax(x):
    x = x - x.max(-1, keepdims=True)
    return x - np.log(np.exp(x).sum(-1, keepdims=True))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="cache/model_q4.onnx"); ap.add_argument("--model", default="model")
    ap.add_argument("--work", default="cache/ref_exact")
    ap.add_argument("--dump-ref", default="", help="write the exact fp32 reference logits for the teacher-forced "
                    "sequence to <path>.bin + <path>.json, so a non-Python runtime (the WASM build) can be "
                    "scored with the same top-1/KL metric instead of only greedy-token matching")
    a = ap.parse_args()
    ref = json.load(open("refs/reference.json"))
    tok = Tokenizer.from_file(os.path.join(a.model, "tokenizer.json"))
    ids = tok.encode(ref["prompt"]).ids
    assert ids == ref["prompt_ids"], "tokenizer mismatch"
    exact = session(build_exact(a.src, a.work))
    ref_toks = greedy(exact, ids); seq = ids + ref_toks
    ref_logits = forced(exact, seq, len(ids)); del exact
    if a.dump_ref:
        os.makedirs(os.path.dirname(a.dump_ref) or ".", exist_ok=True)
        np.ascontiguousarray(ref_logits, np.float32).tofile(a.dump_ref + ".bin")
        with open(a.dump_ref + ".json", "w") as f:
            json.dump({"seq": [int(x) for x in seq], "prompt_len": len(ids),
                       "positions": int(ref_logits.shape[0]), "vocab": int(ref_logits.shape[1]),
                       "ref_tokens": [int(x) for x in ref_toks]}, f)
        print(f"wrote {a.dump_ref}.bin ({ref_logits.nbytes / 2**20:.0f} MB) and {a.dump_ref}.json")
    cand = session(os.path.join(a.model, "model.onnx"))
    toks = greedy(cand, ids)
    m = next((i for i, (x, y) in enumerate(zip(ref_toks, toks)) if x != y), min(len(ref_toks), len(toks)))
    lg = forced(cand, seq, len(ids))
    pa = np.exp(logsoftmax(ref_logits))
    kl = float((pa * (logsoftmax(ref_logits) - logsoftmax(lg))).sum(-1).mean())
    top1 = float((ref_logits.argmax(-1) == lg.argmax(-1)).mean())
    print(f"greedy: {m}/{len(ref_toks)} tokens match reference")
    print(f"teacher-forced: top-1 agreement {top1:.3f}, mean KL {kl:.4f}")
    print("candidate:", tok.decode(toks))


if __name__ == "__main__":
    main()
