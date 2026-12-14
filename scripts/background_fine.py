# BiRefNet lite (MIT) for any GPU. It starts from onnx-community's ONNX and replaces its 20 deformable convolutions,
# which come unrolled into GatherND nodes of up to 784 MB, with row by row GridSample. The weights do not change. It runs
# none of the model's code.
#   python background_fine.py birefnet_lite.onnx background_fine.onnx
import sys, numpy as np, onnx, onnxslim
from onnx import helper as h, numpy_helper as nh
m = onnxslim.slim(sys.argv[1]); g = m.graph
I = {i.name: i for i in g.initializer}; groups = sorted({n.name.split("/atrous_conv/")[0] for n in g.node if "/atrous_conv/" in n.name})
replacements, outside, ini = {}, set(), []


def k(name, v, t=np.float32): ini.append(nh.from_array(np.asarray(v, t), name)); return name


for G in groups:
    N = {n.name[len(G) + 13:]: n for n in g.node if n.name.startswith(G + "/atrous_conv/")}
    off, end = N["offset_conv/Conv"], N["Add_3_output_0"]; x = off.input[0]; mod = N["Mul"].output[0]
    H, W = I[N["Add"].input[0]].dims[-2:]; w = nh.to_array(I[end.input[1]]); b = nh.to_array(I[end.input[2]]); O, C, kh, kw = w.shape; K = kh * kw; pad = kh // 2
    # the offsets output comes as (y, x) per point and GridSample wants (x, y): the order is swapped in its weights
    order = np.arange(2 * K).reshape(K, 2)[:, ::-1].reshape(-1)
    ow, ob = nh.to_array(I[off.input[1]])[order], nh.to_array(I[off.input[2]])[order]
    esc = np.tile([2.0 / (W - 1), 2.0 / (H - 1)], K).astype(np.float32)               # from pixels to -1..1, folded into the weights
    p = G + "/gs/"; o = []
    o.append(h.make_node("Conv", [x, k(p + "ow", ow * esc[:, None, None, None]), k(p + "ob", ob * esc)], [p + "off"], p + "off", kernel_shape=[kh, kw], pads=[pad] * 4))
    base = np.stack(np.broadcast_arrays((np.arange(W, dtype=np.float32) * 2 / (W - 1) - 1)[None, :], (np.arange(H, dtype=np.float32) * 2 / (H - 1) - 1)[:, None]))[None, None]
    k(p + "base", base); k(p + "axis", [1], np.int64); previous = None
    k(p + "f1", [1, kw, 2, H, W], np.int64); k(p + "f2", [1, kw * H, W, 2], np.int64); k(p + "f3", [1, 1, kw * H, W], np.int64); k(p + "f4", [1, C * kw, H, W], np.int64)
    for i in range(kh):
        q = f"{p}{i}_"
        pos = np.array([[(j - pad) * 2 / (W - 1), (i - pad) * 2 / (H - 1)] for j in range(kw)], np.float32).reshape(1, kw, 2, 1, 1)
        if kh > 1:
            o.append(h.make_node("Slice", [p + "off", k(q + "a", [2 * kw * i], np.int64), k(q + "b", [2 * kw * (i + 1)], np.int64), p + "axis"], [q + "o"], q + "o"))
            o.append(h.make_node("Slice", [mod, k(q + "c", [kw * i], np.int64), k(q + "d", [kw * (i + 1)], np.int64), p + "axis"], [q + "m"], q + "m"))
        of, mf = (q + "o", q + "m") if kh > 1 else (p + "off", mod)
        o += [h.make_node("Reshape", [of, p + "f1"], [q + "r"], q + "r"), h.make_node("Add", [q + "r", p + "base"], [q + "s"], q + "s"), h.make_node("Add", [q + "s", k(q + "pos", pos)], [q + "t"], q + "t"),
              h.make_node("Transpose", [q + "t"], [q + "u"], q + "u", perm=[0, 1, 3, 4, 2]), h.make_node("Reshape", [q + "u", p + "f2"], [q + "g"], q + "g"),
              h.make_node("GridSample", [x, q + "g"], [q + "v"], q + "v", align_corners=1, mode="bilinear", padding_mode="zeros"),
              h.make_node("Reshape", [mf, p + "f3"], [q + "n"], q + "n"), h.make_node("Mul", [q + "v", q + "n"], [q + "w"], q + "w")]
        # the kw samples become channels, which is just another reading of the same memory, and a 1 × 1 convolution joins
        # them. With a separate (dilated) convolution the NVIDIA GPU hung in DirectML
        o.append(h.make_node("Reshape", [q + "w", p + "f4"], [q + "x"], q + "x"))
        entry = [q + "x", k(q + "p", w[:, :, i, :].reshape(O, C * kw, 1, 1))] + ([k(q + "bias", b)] if i == kh - 1 else [])
        last = i == kh - 1; so = end.output[0] if kh == 1 else q + "y"
        o.append(h.make_node("Conv", entry, [so], q + "y", kernel_shape=[1, 1]))
        if previous and last: o.append(h.make_node("Add", [previous, so], [end.output[0]], q + "sum"))
        elif previous: o.append(h.make_node("Add", [previous, so], [q + "sum"], q + "sum")); previous = q + "sum"
        else: previous = so
    replacements[end.name] = o; outside |= {n.name for n in N.values() if n.name not in (N["Mul"].name, N["Sigmoid"].name, N["modulator_conv/Conv"].name)}
nodes = []
for n in g.node:
    if n.name in replacements: nodes += replacements[n.name]
    elif n.name not in outside: nodes.append(n)
# output 0..1
out_file = g.output[0].name
if not any(n.op_type == "Sigmoid" and n.output[0] == out_file for n in nodes): nodes.append(h.make_node("Sigmoid", [out_file], ["alpha"], "alpha")); g.output[0].name = "alpha"
del g.node[:]; g.node.extend(nodes); g.initializer.extend(ini)
used_items = {i for n in g.node for i in n.input}; live_items = [i for i in g.initializer if i.name in used_items]; del g.initializer[:]; g.initializer.extend(live_items); del g.value_info[:]


def clean():
    """Nodes and weights that never reach the output, and repeated weights (the network goes through the same trunk twice)"""
    P = {o: n for n in g.node for o in n.output}; live_items, stack = set(), [o.name for o in g.output]
    while stack:
        n = P.get(stack.pop())
        if n is not None and id(n) not in live_items: live_items.add(id(n)); stack += n.input
    L = [n for n in g.node if id(n) in live_items]; del g.node[:]; g.node.extend(L)
    seen, changes, W = {}, {}, []
    used_items = {i for n in g.node for i in n.input}
    for i in g.initializer:
        if i.name not in used_items: continue
        c = (i.data_type, tuple(i.dims), nh.to_array(i).tobytes())
        if c in seen: changes[i.name] = seen[c]
        else: seen[c] = i.name; W.append(i)
    del g.initializer[:]; g.initializer.extend(W)
    for n in g.node:
        for j, e in enumerate(n.input):
            if e in changes: n.input[j] = changes[e]


# the image pieces entering the decoder came in 1,360 loose slices. It is a reshape
for n in list(g.node):
    if n.op_type == "Concat" and n.name.startswith("/decoder/Concat") and len(n.input) in (16, 64, 256, 1024):
        l = int(round(len(n.input) ** 0.5)); t = 1024 // l; q = n.name + "/chunks"
        g.initializer.extend([nh.from_array(np.array([1, 3, l, t, l, t], np.int64), q + "a"), nh.from_array(np.array([1, 3 * l * l, t, t], np.int64), q + "b")])
        j = list(g.node).index(n); g.node.remove(n)
        for d, x in enumerate([h.make_node("Reshape", [g.input[0].name, q + "a"], [q + "1"], q + "1"), h.make_node("Transpose", [q + "1"], [q + "2"], q + "2", perm=[0, 4, 2, 1, 3, 5]),
                               h.make_node("Reshape", [q + "2", q + "b"], [n.output[0]], q + "3")]): g.node.insert(j + d, x)
clean(); m = onnxslim.slim(m); g = m.graph; clean(); onnx.checker.check_model(m); onnx.save(m, sys.argv[2])
from collections import Counter
print(len(m.graph.node), "nodes", Counter(n.op_type for n in m.graph.node).most_common(22))

# half precision, half the file and memory. GridSample coordinates stay at 32 bits: at 16 they move by up to 0.06 pixels
if len(sys.argv) > 3:
    from onnxruntime.transformers.float16 import convert_float_to_float16
    coord = [n.name for n in g.node if "/gs/" in n.name and n.op_type in ("Reshape", "Add", "Transpose", "Slice", "Conv", "GridSample") and n.name.split("_")[-1] in ("o", "r", "s", "t", "u", "g", "v")] + [n.name for n in g.node if n.name.endswith("/gs/off")]
    m16 = convert_float_to_float16(m, keep_io_types=True, node_block_list=coord, disable_shape_infer=False)
    onnx.save(m16, sys.argv[3]); print("half precision,", Counter(n.op_type for n in m16.graph.node)["Cast"], "type casts")
