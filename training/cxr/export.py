"""Export TorchXRayVision densenet121-res224-all to one FP16 ONNX file that also carries the influence maps.

    uv run python -m cxr.export        (from training/, writes ../out/)
"""

import hashlib
import json
from pathlib import Path
from typing import NamedTuple

import onnx
import torch
import torchxrayvision as xrv
from onnxconverter_common import float16

WEIGHTS = "densenet121-res224-all"
CACHE_DIR = "D:/dev-cache/xrv/" if Path("D:/").exists() else None
OUT = Path(__file__).resolve().parents[2] / "out"
NAME = "cxr-densenet121"
PRECISION = "fp16"  # decided by spike S2, 2026-12-22


class Loaded(NamedTuple):
    model: torch.nn.Module  # returns logits
    labels: list[str]
    thresholds: list[float]


def load_model() -> Loaded:
    model = xrv.models.DenseNet(weights=WEIGHTS, cache_dir=CACHE_DIR)
    labels, thresholds = list(model.pathologies), model.op_threshs.tolist()
    model.op_threshs = None
    model.apply_sigmoid = False
    return Loaded(model.eval(), labels, thresholds)


class CxrExport(torch.nn.Module):
    """input: [1,1,224,224] -> output: [1,900] = 18 logits, then 18 maps of 7x7 (row-major)"""

    def __init__(self, model):
        super().__init__()
        self.features, self.classifier = model.features, model.classifier

    def forward(self, x):
        f = torch.relu(self.features(x))  # [1,1024,7,7]
        logits = self.classifier(f.mean(dim=(2, 3)))  # [1,18]
        cams = torch.einsum("bchw,kc->bkhw", f, self.classifier.weight)
        return torch.cat([logits, cams.flatten(1)], dim=1)


def export(out: Path = OUT) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    loaded = load_model()
    path = out / f"{NAME}.onnx"
    torch.onnx.export(
        CxrExport(loaded.model).eval(), torch.zeros(1, 1, 224, 224), str(path),
        opset_version=17, input_names=["input"], output_names=["output"], dynamo=False,
    )
    onnx.save(float16.convert_float_to_float16(onnx.load(str(path)), keep_io_types=True), str(path))
    data = path.read_bytes()
    meta = {
        "sha256": hashlib.sha256(data).hexdigest(),
        "bytes": len(data),
        "precision": PRECISION,
        "labels": loaded.labels,
        "thresholds": loaded.thresholds,
    }
    (out / f"{NAME}.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8", newline="\n")
    return meta


if __name__ == "__main__":
    print(json.dumps(export(), indent=2))
