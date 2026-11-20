# Experiment (rejected): rewrite MatMulNBits to DynamicQuantizeMatMul (int8 weights, per-tensor dynamic int8 activations).
# Usage: python tools/experiments/to_dqmm.py model model_dqmm [keep_down]; cp model/tokenizer*.json model_dqmm/
#        python tools/verify.py --model model_dqmm
# Result: fails the quality gate on Qwen2.5 (activation outliers). See docs/FINDINGS.md section 4.
# Rewrite MatMulNBits -> com.microsoft.DynamicQuantizeMatMul (int8 weights, per-column scale), streaming.
import onnx, numpy as np, os, sys
from onnx import helper as h, TensorProto
src_dir, out_dir = sys.argv[1], sys.argv[2]
skip_down = len(sys.argv) > 3 and sys.argv[3] == 'keep_down'
m = onnx.load(f'{src_dir}/model.onnx', load_external_data=False); g = m.graph
ini = {i.name: i for i in g.initializer}
src = np.memmap(f'{src_dir}/model.onnx_data', np.uint8, 'r')
os.makedirs(out_dir, exist_ok=True)
out = open(f'{out_dir}/model.onnx_data', 'wb'); off = 0
def raw(t):
    e = {x.key: x.value for x in t.external_data}; o, n = int(e['offset']), int(e['length'])
    return src[o:o + n]
def emit(name, arr, dtype):
    global off
    pad = (-off) % 64; out.write(b'\0' * pad); off += pad
    b = np.ascontiguousarray(arr).tobytes(); out.write(b)
    t = TensorProto(name=name, data_type=dtype, dims=list(arr.shape), data_location=TensorProto.EXTERNAL)
    for k, v in (('location', 'model.onnx_data'), ('offset', str(off)), ('length', str(len(b)))):
        x = t.external_data.add(); x.key, x.value = k, v
    off += len(b); return t
new_nodes, new_inits, dropped = [], [], set()
converted = 0
for n in g.node:
    if n.op_type != 'MatMulNBits' or (skip_down and 'down_proj' in n.name):
        new_nodes.append(n); continue
    at = {a.name: h.get_attribute_value(a) for a in n.attribute}
    K, N, bits, bs = at['K'], at['N'], at['bits'], at['block_size']
    q = raw(ini[n.input[1]]).reshape(N, K // bs, -1)
    s = np.frombuffer(raw(ini[n.input[2]]).tobytes(), np.float32).reshape(N, K // bs)
    if bits == 4:
        v = np.empty((N, K // bs, bs), np.float32); v[..., 0::2] = q & 15; v[..., 1::2] = q >> 4; v -= 8
    else:
        v = q.astype(np.float32) - 128
    W = (v * s[..., None]).reshape(N, K); del v
    sc = np.abs(W).max(1) / 127.0; sc[sc == 0] = 1e-8
    B = np.clip(np.rint(W / sc[:, None]), -127, 127).astype(np.int8).T      # [K, N]
    bn = n.name.replace('/', '_') + '_i8'
    new_inits += [emit(bn, B, TensorProto.INT8), emit(bn + '_scale', sc.astype(np.float32), TensorProto.FLOAT)]
    new_nodes.append(h.make_node('DynamicQuantizeMatMul', [n.input[0], bn, bn + '_scale'], list(n.output), name=n.name + '_DQMM', domain='com.microsoft'))
    if n.input[1] != 'tied_q8': dropped.update(n.input[1:])
    else: dropped.add(n.input[2])
    converted += 1
# copy remaining initializers that are still used
used = {i for n in new_nodes for i in n.input}
keep = []
for t in g.initializer:
    if t.name in dropped or t.name not in used: continue
    if t.data_location == TensorProto.EXTERNAL:
        dt = onnx.helper.tensor_dtype_to_np_dtype(t.data_type)
        arr = np.frombuffer(raw(t).tobytes(), dt).reshape(list(t.dims)); keep.append(emit(t.name, arr, t.data_type))
    else: keep.append(t)
del g.node[:]; g.node.extend(new_nodes); del g.initializer[:]; g.initializer.extend(keep + new_inits)
out.close()
onnx.save(m, f'{out_dir}/model.onnx')
print(f'converted {converted} MatMulNBits, data {off/2**30:.2f} GiB')
