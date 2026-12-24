"""Every Conv3d and ConvTranspose3d becomes Conv2d work over the depth slices, with the same numbers and no size written
into the traced graph. ONNX Runtime Web runs the 2D convolutions on WebGPU many times faster than the 3D ones, and one
export at a tiny patch then serves every patch size the network itself takes (for a U-Net with four poolings, every
side a multiple of 16)."""

import torch
from torch import nn


class Conv3dAsConv2d(nn.Module):
    """The depth neighbours are summed one Conv2d at a time: stacking them as channels triples the largest tensor."""

    def __init__(self, c: nn.Conv3d):
        super().__init__()
        if c.groups != 1 or c.dilation != (1, 1, 1) or c.padding_mode != "zeros" or isinstance(c.padding, str):
            raise ValueError(f"not rewritten: {c}")
        self.depth, height, width = c.kernel_size
        self.stride, self.pad = c.stride[0], c.padding[0]
        self.parts = nn.ModuleList()
        for k in range(self.depth):
            m = nn.Conv2d(c.in_channels, c.out_channels, (height, width), c.stride[1:], c.padding[1:], bias=c.bias is not None and k == 0)
            m.weight.data = c.weight.data[:, :, k].clone()
            if m.bias is not None:
                m.bias.data = c.bias.data.clone()
            self.parts.append(m)

    def forward(self, x):
        x = x[0].transpose(0, 1)
        if self.pad:
            zeros = torch.zeros_like(x[: self.pad])
            x = torch.cat([zeros, x, zeros], 0)
        y = None
        for k, m in enumerate(self.parts):
            # slice k of every kernel window: windows start every `stride` slices and are `depth` long
            v = m(x[k : x.shape[0] - (self.depth - 1 - k) : self.stride])
            y = v if y is None else y + v
        return y.transpose(0, 1)[None]


class ConvTranspose3dAsConv2d(nn.Module):
    """Only for kernel == stride, the upsampling of a U-Net: each input slice makes its own `depth` output slices."""

    def __init__(self, c: nn.ConvTranspose3d):
        super().__init__()
        plain = c.padding == (0, 0, 0) and c.output_padding == (0, 0, 0) and c.dilation == (1, 1, 1) and c.groups == 1
        if c.kernel_size != c.stride or not plain:
            raise ValueError(f"only a plain kernel == stride upsampling is rewritten: {c}")
        self.depth, self.out = c.kernel_size[0], c.out_channels
        self.conv = nn.ConvTranspose2d(c.in_channels, c.out_channels * self.depth, c.kernel_size[1:], c.stride[1:], bias=c.bias is not None)
        w = c.weight.data
        self.conv.weight.data = w.permute(0, 2, 1, 3, 4).reshape(w.shape[0], -1, *c.kernel_size[1:]).clone()
        if c.bias is not None:
            self.conv.bias.data = c.bias.data.repeat(self.depth)

    def forward(self, x):
        y = self.conv(x[0].transpose(0, 1))
        return y.reshape(-1, self.out, y.shape[2], y.shape[3]).transpose(0, 1)[None]


def rewrite(module: nn.Module) -> nn.Module:
    for name, child in list(module.named_children()):
        if isinstance(child, nn.Conv3d):
            setattr(module, name, Conv3dAsConv2d(child))
        elif isinstance(child, nn.ConvTranspose3d):
            setattr(module, name, ConvTranspose3dAsConv2d(child))
        else:
            rewrite(child)
    return module
