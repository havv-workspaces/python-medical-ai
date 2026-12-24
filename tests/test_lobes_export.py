"""The download is checked before it is kept, and the FP16 file does its work in FP16."""

import pytest
import torch
from torch import nn

from lobes import export


def test_a_download_with_the_wrong_hash_is_not_kept(tmp_path, monkeypatch):
    served = tmp_path / "served.zip"
    served.write_bytes(b"<html>proxy error</html>")
    monkeypatch.setattr(export, "URL", served.as_uri())
    monkeypatch.setattr(export, "CACHE_DIR", tmp_path / "cache")
    with pytest.raises(RuntimeError, match="SHA-256"):
        export.weights_zip()
    assert list((tmp_path / "cache").iterdir()) == []


class Largest(nn.Module):
    def forward(self, x):
        return torch.maximum(x.amax(1, keepdim=True), (x * 2).amax(1, keepdim=True))


def test_the_fp16_file_takes_its_maxima_in_fp16(tmp_path):
    path = tmp_path / "max.onnx"
    torch.onnx.export(Largest(), torch.zeros(1, 3, 2), str(path), opset_version=17, input_names=["input"], output_names=["output"], dynamo=False)
    model = export.to_fp16(str(path))
    # the one Cast to FP32 is the answer's: nothing goes back to FP32 in the middle
    to_fp32 = [n.output[0] for n in model.graph.node if n.op_type == "Cast" and any(a.name == "to" and a.i == 1 for a in n.attribute)]
    assert to_fp32 == ["output"]
