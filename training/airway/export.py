"""Export TotalSegmentator `lung_vessels` (Dataset117) to one FP16 ONNX file that says, per voxel, how much more likely
"airway" is than anything else.

    uv run python -m airway.export        (from training/, writes ../out/)
"""

import hashlib
import json
import tempfile
import zipfile
from pathlib import Path

import numpy as np
import numpy.core.multiarray
import onnx
import onnxruntime
import torch
from dynamic_network_architectures.architectures.unet import PlainConvUNet
from torch import nn

from lobes.conv2d import rewrite
from lobes.export import CACHE_DIR, OUT, fetch_zip, to_fp16

URL = "https://github.com/wasserth/TotalSegmentator/releases/download/v2.5.0-weights/Dataset117_lung_airways_arteries_veins_282subj.zip"
SHA256 = "bdd71e8cf8c38351cf82ead0f854b93b92ea39406633f5a9e85cc72a902fa56e"
NAME = "airway-totalseg-117"
AIRWAY = 1
# the sides the network takes are multiples of these
TRACE = (1, 1, 32, 64, 64)


def weights_zip() -> Path:
    return fetch_zip(URL, SHA256, CACHE_DIR / "Dataset117.zip")


class Margin(nn.Module):
    """One channel out of the class logits: airway minus the best of the others. Above 0 the voxel is airway."""

    def forward(self, x):
        rest = torch.cat([x[:, :AIRWAY], x[:, AIRWAY + 1 :]], 1)
        return x[:, AIRWAY : AIRWAY + 1] - rest.amax(1, keepdim=True)


def load_model(folder: Path) -> nn.Module:
    c = json.loads((folder / "plans.json").read_text(encoding="utf-8"))["configurations"]["3d_fullres"]
    labels = json.loads((folder / "dataset.json").read_text(encoding="utf-8"))["labels"]
    if labels["lung_airways"] != AIRWAY:
        raise RuntimeError(f"the airway is not class {AIRWAY}: {labels}")
    a = c["architecture"]["arch_kwargs"]
    net = PlainConvUNet(
        1, a["n_stages"], a["features_per_stage"], nn.Conv3d, a["kernel_sizes"], a["strides"], a["n_conv_per_stage"],
        len(labels), a["n_conv_per_stage_decoder"], conv_bias=True, norm_op=nn.InstanceNorm3d,
        norm_op_kwargs={"eps": 1e-5, "affine": True}, nonlin=nn.LeakyReLU, nonlin_kwargs={"inplace": True},
        deep_supervision=False,
    )
    # nothing but tensors and numpy numbers is ever unpickled
    scalar = numpy.core.multiarray.scalar
    torch.serialization.add_safe_globals([scalar, (scalar, "numpy.core.multiarray.scalar"), np.dtype] + [type(np.dtype(t)) for t in ("f4", "f8", "i8")])
    state = torch.load(folder / "checkpoint_final.pth", map_location="cpu", weights_only=True)
    weights = {k.replace("_orig_mod.", ""): v for k, v in state["network_weights"].items()}
    result = net.load_state_dict(weights, strict=False)
    extra = [k for k in result.unexpected_keys if not k.startswith("decoder.seg_layers.")]
    if result.missing_keys or extra:
        raise RuntimeError(f"weights do not fit: missing {result.missing_keys[:4]}, unexpected {extra[:4]}")
    return net.eval()


def difference(got: np.ndarray, want: np.ndarray) -> float:
    """The largest difference between the file's answer and PyTorch's. FP16 rounds (about 0.2 on margins of -50), which
    is fine; a voxel that changes side, or a difference that rounding cannot explain, is not."""
    error = float(np.abs(got - want).max())
    if not error < 0.5 or ((got > 0) != (want > 0)).any():
        raise RuntimeError(f"the exported file answers differently from PyTorch: {error}")
    return error


def export(out: Path = OUT) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{NAME}.onnx"
    source = weights_zip()
    with tempfile.TemporaryDirectory(dir=CACHE_DIR) as tmp, zipfile.ZipFile(source) as archive:
        # only the three files that are read, each to a name chosen here
        for wanted in ("plans.json", "dataset.json", "checkpoint_final.pth"):
            member = next(n for n in archive.namelist() if n.rsplit("/", 1)[-1] == wanted and "3d_fullres" in n)
            (Path(tmp) / wanted).write_bytes(archive.read(member))
        net = load_model(Path(tmp))
        # noise holds no airway, so here `difference` only bounds the rounding. No made-up picture is airway to the model:
        # that no voxel changes side was compared on a real CT (MODELS.md).
        patch = torch.randn(TRACE, generator=torch.Generator().manual_seed(0))
        with torch.inference_mode():
            expected = Margin()(net(patch)).numpy()
        whole = nn.Sequential(rewrite(net), Margin()).eval()
        axes = {n: {2: "d", 3: "h", 4: "w"} for n in ("input", "margin")}
        torch.onnx.export(
            whole, torch.zeros(TRACE), str(path), opset_version=17,
            input_names=["input"], output_names=["margin"], dynamic_axes=axes, dynamo=False,
        )
    onnx.save(to_fp16(str(path)), str(path))
    options = onnxruntime.SessionOptions()
    options.intra_op_num_threads = 3
    session = onnxruntime.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
    try:
        error = difference(session.run(None, {"input": patch.numpy()})[0], expected)
    except RuntimeError:
        path.unlink()
        raise
    data = path.read_bytes()
    meta = {"sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data)}
    (out / f"{NAME}.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8", newline="\n")
    return meta | {"max_error": error}


if __name__ == "__main__":
    torch.set_num_threads(3)
    print(json.dumps(export(), indent=2))
