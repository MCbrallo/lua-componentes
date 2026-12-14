# Exports a character-level wav2vec2 word aligner from a local folder to ONNX.
#   python export_aligner.py <model folder> <output.onnx>
# Needs torch, transformers and onnx. Input is 16 kHz speech normalized to zero mean and unit variance, shape (1, samples); output is the
# log probability of every character every 20 ms, shape (1, frames, characters). Weights stay in 32 bits; shrink_onnx.py makes them smaller.
import sys, os, torch
from transformers import Wav2Vec2ForCTC


class Voice(torch.nn.Module):
    def __init__(s, m): super().__init__(); s.m = m
    def forward(s, voice): return torch.log_softmax(s.m(voice).logits, -1)


torch.set_num_threads(8)
m = Wav2Vec2ForCTC.from_pretrained(sys.argv[1], attn_implementation="eager").eval()
# the positional convolution uses weight normalization; fold it before exporting
try: torch.nn.utils.parametrize.remove_parametrizations(m.wav2vec2.encoder.pos_conv_embed.conv, "weight")
except Exception: torch.nn.utils.remove_weight_norm(m.wav2vec2.encoder.pos_conv_embed.conv)
x = torch.randn(1, 16000 * 5)
with torch.no_grad():
    torch.onnx.export(Voice(m), (x,), sys.argv[2], input_names=["voice"], output_names=["letters"], dynamic_axes={"voice": {1: "samples"}, "letters": {1: "frames"}}, opset_version=17, dynamo=False)
print(os.path.getsize(sys.argv[2]) >> 20, "MB", flush=True)
