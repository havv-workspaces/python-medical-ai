"""SegResNet's trilinear x2 (align_corners=False) as bilinear per slice plus a linear step along the depth, with 4D
tensors only, so ONNX Runtime Web keeps it on the graphics card. Batch is 1."""

import torch
from torch import nn


class Up2x(nn.Module):
    def forward(self, x):
        x = x[0].transpose(0, 1)  # d, c, h, w
        x = nn.functional.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
        before = torch.cat([x[:1], x[:-1]], 0)
        after = torch.cat([x[1:], x[-1:]], 0)
        near = x * 0.75
        x = torch.stack([near + before * 0.25, near + after * 0.25], 1).flatten(0, 1)
        return x.transpose(0, 1)[None]
