"""Exports Real-ESRGAN realesr-general-x4v3 to ONNX for Lua's photo upscaling (upscale_x4.onnx).

    python upscale_x4.py realesr-general-x4v3.pth upscale_x4.onnx

The .pth is in https://github.com/xinntao/Real-ESRGAN/releases/tag/v0.2.5.0. The network is SRVGGNetCompact as
Real-ESRGAN defines it, written out here so that only torch is needed. The weights go in unchanged, in 32 bits.
Input: RGB between 0 and 1, (1, 3, h, w). Output: (1, 3, 4h, 4w).
"""
import sys

import torch
from torch import nn
from torch.nn import functional as F


class SRVGGNetCompact(nn.Module):
    def __init__(s, feat=64, convs=32, scale=4):
        super().__init__()
        s.scale = scale
        layers = [nn.Conv2d(3, feat, 3, 1, 1), nn.PReLU(feat)]
        for _ in range(convs):
            layers += [nn.Conv2d(feat, feat, 3, 1, 1), nn.PReLU(feat)]
        layers.append(nn.Conv2d(feat, 3 * scale * scale, 3, 1, 1))
        s.body = nn.Sequential(*layers)

    def forward(s, x):
        return F.pixel_shuffle(s.body(x), s.scale) + F.interpolate(x, scale_factor=s.scale, mode="nearest")


if __name__ == "__main__":
    m = SRVGGNetCompact()
    m.load_state_dict(torch.load(sys.argv[1], map_location="cpu", weights_only=True)["params"])
    torch.onnx.export(m.eval(), (torch.rand(1, 3, 64, 64),), sys.argv[2], input_names=["image"], output_names=["upscaled"],
                      dynamic_axes={"image": {2: "h", 3: "w"}, "upscaled": {2: "H", 3: "W"}}, opset_version=17, dynamo=False)
