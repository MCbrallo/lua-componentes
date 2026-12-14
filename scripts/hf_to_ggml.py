# Converts a fine-tuned Whisper from Hugging Face (safetensors) to the whisper.cpp format.
#   python hf_to_ggml.py <model.safetensors> <template.bin> <output.bin>
# The template is the same base Whisper already in whisper.cpp format and at the wanted size (ggml-large-v3-turbo-q5_0.bin from
# ggerganov/whisper.cpp). Hyperparameters, mel filters, vocabulary and the bit width of every tensor come from it, since fine-tuning does
# not change them. Only the weights are replaced, one by one and by name. Needs only numpy. Fed the base model it reproduces the template
# byte for byte.
import sys, json, struct, numpy as np

source, template, output = sys.argv[1:4]
with open(source, "rb") as f: n = struct.unpack("<Q", f.read(8))[0]; head = json.loads(f.read(n))
data = np.memmap(source, np.uint8, "r", offset=8 + n); KIND = dict(F32=np.float32, F16=np.float16)


def weight(name):
    c = head[name]; a, b = c["data_offsets"]
    return np.frombuffer(data[a:b].tobytes(), KIND[c["dtype"]]).reshape(c["shape"])


def hf_name(n):
    """The Hugging Face name of the whisper.cpp tensor n"""
    for a, b in (("decoder.token_embedding.weight", "decoder.embed_tokens.weight"), ("positional_embedding", "embed_positions.weight"), (".blocks.", ".layers."), ("cross_attn_ln", "encoder_attn_layer_norm"), ("attn_ln", "self_attn_layer_norm"),
                 ("cross_attn.", "encoder_attn."), (".attn.", ".self_attn."), (".query.", ".q_proj."), (".key.", ".k_proj."), (".value.", ".v_proj."), (".out.", ".out_proj."), (".mlp.0.", ".fc1."), (".mlp.2.", ".fc2."),
                 (".mlp_ln.", ".final_layer_norm."), ("encoder.ln_post", "encoder.layer_norm"), ("decoder.ln.", "decoder.layer_norm.")):
        if a == ".attn." and "encoder_attn." in n: continue
        n = n.replace(a, b) if not (a == "attn_ln" and "encoder_attn" in n) else n
    return "model." + n


def q5(w):
    """5 bits in blocks of 32, like ggml's quantize_row_q5_0"""
    x = w.astype(np.float32).reshape(-1, 32); m = x[np.arange(len(x)), np.abs(x).argmax(1)]; d = m / -16; inv = np.divide(1, d, out=np.zeros_like(d), where=d != 0)
    q = np.minimum(31, (x * inv[:, None] + 16.5).astype(np.int8)).astype(np.uint8); out = np.zeros((len(x), 22), np.uint8)
    out[:, :2] = d.astype(np.float16).view(np.uint8).reshape(-1, 2)
    out[:, 2:6] = np.packbits(q >> 4, axis=1, bitorder="little"); out[:, 6:] = (q[:, :16] & 15) | (q[:, 16:] & 15) << 4
    return out.tobytes()


f = open(template, "rb"); g = open(output, "wb")
def clone(n): b = f.read(n); g.write(b); return b
clone(4); clone(44); nm, nf = struct.unpack("<2i", clone(8)); clone(4 * nm * nf)
for _ in range(struct.unpack("<i", clone(4))[0]): clone(struct.unpack("<i", clone(4))[0])
used, changed = set(), []
while True:
    c = f.read(12)
    if len(c) < 12: break
    g.write(c); nd, ln, ft = struct.unpack("<3i", c); d = struct.unpack(f"<{nd}i", clone(4 * nd)); name = clone(ln).decode(); n = int(np.prod(d))
    old = f.read({0: 4 * n, 1: 2 * n, 6: n // 32 * 22}[ft]); w = weight(hf_name(name)); used.add(hf_name(name))
    assert w.size == n and [x for x in w.shape if x > 1] == [x for x in d[::-1] if x > 1], (name, w.shape, d)
    b = w.astype(np.float32).tobytes() if ft == 0 else w.astype(np.float16).tobytes() if ft == 1 else q5(w.astype(np.float16)); assert len(b) == len(old); g.write(b); changed.append(b != old)
g.close(); unused = {k for k in head if k != "__metadata__"} - used - {"proj_out.weight"}
print(len(used), "tensors. Unused:", unused or "none", f". Different from the template: {sum(changed)} of {len(changed)}")
