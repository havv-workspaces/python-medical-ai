"""The trilinear step is rewritten into 4D operations so that it stays on the graphics card: the numbers must not move."""

import torch
from torch import nn

from brain.network import SegResNet
from brain.upsample import Up2x


def test_up2x_is_trilinear_without_aligned_corners():
    x = torch.randn(1, 3, 4, 6, 5, generator=torch.Generator().manual_seed(0))
    want = nn.functional.interpolate(x, scale_factor=2, mode="trilinear", align_corners=False)
    assert torch.allclose(Up2x()(x), want, atol=1e-5)


def test_the_network_gives_three_maps_the_size_of_its_four_channel_input():
    assert SegResNet().eval()(torch.zeros(1, 4, 16, 24, 32)).shape == (1, 3, 16, 24, 32)
