"""Split an ONNX model's external data into shards a browser will actually fetch.

Chromium fails a single `fetch` of a ~2.3 GB file outright ("Failed to fetch"), while curl pulls the same
bytes in half a second and smaller files from the same directory load fine. That blocks any model whose
weights land in one big external-data file -- Qwen2.5 Coder 3B is 2.296 GB -- on both execution providers,
since both go through fetch.

This rewrites the external-data references to point at several smaller files. Nothing about the weights
changes; only which file each tensor lives in and at what offset.

It also writes model.json, a manifest listing the shards, because JavaScript cannot reasonably parse the
ONNX protobuf to discover them. workbench/worker.mjs reads it when present and falls back to a single
model.onnx_data when it is absent.

Usage: python3 tools/shard_external.py model-3b [--max-bytes 1000000000]
"""

import argparse
import json
import os

import onnx
from onnx import external_data_helper as edh

ap = argparse.ArgumentParser()
ap.add_argument("model_dir")
ap.add_argument("--data", default="model.onnx_data", help="existing single external-data file")
ap.add_argument("--max-bytes", type=int, default=1_000_000_000,
                help="target shard size. Well under Chromium's limit, and small enough that a failed "
                     "fetch retries cheaply.")
a = ap.parse_args()

model_path = os.path.join(a.model_dir, "model.onnx")
src_path = os.path.join(a.model_dir, a.data)
if not os.path.exists(src_path):
    raise SystemExit(f"{src_path} not found")

model = onnx.load(model_path, load_external_data=False)
tensors = [t for t in edh._get_all_tensors(model) if edh.uses_external_data(t)]
if not tensors:
    raise SystemExit("no external-data tensors; nothing to shard")

# Read each tensor's bytes straight out of the existing file rather than materialising the whole model:
# the point of this tool is to handle files too big to hold comfortably in memory.
plan = []
for t in tensors:
    info = {e.key: e.value for e in t.external_data}
    plan.append((t, int(info.get("offset", 0)), int(info["length"])))

shards, cur, cur_bytes = [], [], 0
for item in plan:
    if cur and cur_bytes + item[2] > a.max_bytes:
        shards.append(cur)
        cur, cur_bytes = [], 0
    cur.append(item)
    cur_bytes += item[2]
if cur:
    shards.append(cur)

names = [f"model.onnx_data.{i}" for i in range(len(shards))]
with open(src_path, "rb") as src:
    for name, group in zip(names, shards):
        with open(os.path.join(a.model_dir, name), "wb") as dst:
            offset = 0
            for tensor, src_off, length in group:
                src.seek(src_off)
                remaining = length
                while remaining:
                    chunk = src.read(min(remaining, 1 << 24))
                    if not chunk:
                        raise SystemExit(f"unexpected EOF reading {length} bytes at {src_off}")
                    dst.write(chunk)
                    remaining -= len(chunk)
                del tensor.external_data[:]
                for k, v in (("location", name), ("offset", str(offset)), ("length", str(length))):
                    e = tensor.external_data.add()
                    e.key, e.value = k, v
                offset += length

onnx.save(model, model_path)
sizes = [os.path.getsize(os.path.join(a.model_dir, n)) for n in names]
with open(os.path.join(a.model_dir, "model.json"), "w") as f:
    json.dump({"externalData": names, "bytes": sizes, "total": sum(sizes)}, f, indent=2)

print(f"sharded {sum(sizes) / 2**30:.2f} GB into {len(names)} files:")
for n, s in zip(names, sizes):
    print(f"   {n}  {s / 2**20:8.1f} MB")
print(f"wrote {a.model_dir}/model.json")
print(f"the original {a.data} is now unused; delete it once a load succeeds")
