"""Export MONAI's `brats_mri_segmentation` (SegResNet, trained on BraTS 2018) to one FP16 ONNX file: four MRI sequences
in, three logits out (tumour core, whole tumour, enhancing). Above 0 the voxel is inside.

    uv run python -m brain.export        (from training/, writes ../out/)
"""

import hashlib
import json
from pathlib import Path

import numpy as np
import onnx
import onnxruntime
import torch
from onnxconverter_common import float16

from brain.network import SegResNet
from lobes.conv2d import rewrite
from lobes.export import CACHE_DIR, OUT, fetch_zip

URL = "https://huggingface.co/MONAI/brats_mri_segmentation/resolve/main/models/model.pt"
SHA256 = "860ccb3f1c21c99d0410ad8a1ac4ef6b8fab60cec0a503b0ba42675741a750ae"
NAME = "brain-brats18"
CHECK = (1, 4, 64, 96, 96)


def load_model(path: Path) -> torch.nn.Module:
    net = SegResNet()
    state = torch.load(path, map_location="cpu", weights_only=True)
    net.load_state_dict(state.get("model", state), strict=True)
    return net.eval()


def export(out: Path = OUT) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{NAME}.onnx"
    net = load_model(fetch_zip(URL, SHA256, CACHE_DIR / "brats_mri_segmentation.pt"))
    # noise holds no tumour: this bounds what rewriting and rounding change, no more
    patch = torch.randn(CHECK, generator=torch.Generator().manual_seed(0))
    with torch.inference_mode():
        expected = net(patch).numpy()
    net = rewrite(net)
    axes = {n: {2: "d", 3: "h", 4: "w"} for n in ("input", "output")}
    torch.onnx.export(net, torch.zeros(1, 4, 32, 64, 64), str(path), opset_version=17, input_names=["input"], output_names=["output"], dynamic_axes=axes, dynamo=False)
    onnx.save(float16.convert_float_to_float16(onnx.load(str(path)), keep_io_types=True), str(path))
    options = onnxruntime.SessionOptions()
    options.intra_op_num_threads = 3
    session = onnxruntime.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
    try:
        got = session.run(None, {"input": patch.numpy()})[0]
        error = float(np.abs(got - expected).max())
        if not error < 0.1 or ((got > 0) != (expected > 0)).any():
            raise RuntimeError(f"the exported file answers differently from PyTorch: {error}")
    except Exception:
        path.unlink()
        raise
    data = path.read_bytes()
    meta = {"sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data)}
    (out / f"{NAME}.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8", newline="\n")
    return meta | {"max_error": error}


if __name__ == "__main__":
    torch.set_num_threads(3)
    print(json.dumps(export(), indent=2))
