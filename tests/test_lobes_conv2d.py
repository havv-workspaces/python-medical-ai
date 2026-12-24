"""The Conv3d -> Conv2d rewrite must give the same numbers, at any size, from one export."""

import io

import numpy as np
import pytest
import onnxruntime as ort
import torch
from torch import nn

from lobes.conv2d import rewrite


def small_net():
    torch.manual_seed(0)
    return nn.Sequential(
        nn.Conv3d(1, 4, 3, padding=1),
        nn.Conv3d(4, 8, 3, stride=2, padding=1),
        nn.ConvTranspose3d(8, 4, 2, 2),
        nn.Conv3d(4, 2, 1),
    ).eval()


def test_rewrite_matches_3d():
    x = torch.randn(1, 1, 8, 16, 16)
    net = small_net()
    with torch.no_grad():
        want = net(x)
    flat = rewrite(net)
    assert not any(isinstance(m, (nn.Conv3d, nn.ConvTranspose3d)) for m in flat.modules())
    with torch.no_grad():
        assert float((flat(x) - want).abs().max()) < 1e-5

    buffer = io.BytesIO()
    axes = {n: {2: "d", 3: "h", 4: "w"} for n in ("input", "output")}
    torch.onnx.export(
        flat, torch.zeros(1, 1, 4, 8, 8), buffer, opset_version=17,
        input_names=["input"], output_names=["output"], dynamic_axes=axes, dynamo=False,
    )
    # traced small, run larger: no size may be written into the graph
    session = ort.InferenceSession(buffer.getvalue(), providers=["CPUExecutionProvider"])
    got = session.run(None, {"input": x.numpy()})[0]
    assert np.abs(got - want.numpy()).max() < 1e-4


@pytest.mark.parametrize(
    "layer",
    [
        nn.Conv3d(1, 2, 3, dilation=2),
        nn.Conv3d(1, 2, 3, padding=1, padding_mode="reflect"),
        nn.Conv3d(2, 2, 3, groups=2),
        nn.ConvTranspose3d(1, 2, 2, 2, output_padding=1),
        nn.ConvTranspose3d(1, 2, 2, 2, padding=1),
    ],
    ids=["dilation", "padding_mode", "groups", "output_padding", "padding"],
)
def test_rewrite_refuses_what_it_would_change(layer):
    with pytest.raises(ValueError):
        rewrite(nn.Sequential(layer))
