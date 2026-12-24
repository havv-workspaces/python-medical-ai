"""Export TotalSegmentator v2 3 mm (Dataset297) to one FP16 ONNX file: background, five lung lobes and trachea.

    uv run python -m lobes.export        (from training/, writes ../out/)
"""

import hashlib
import json
import shutil
import tempfile
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import numpy.core.multiarray
import onnx
import torch
from dynamic_network_architectures.architectures.unet import PlainConvUNet
from onnxconverter_common import float16
from torch import nn

from lobes.conv2d import rewrite

URL = "https://github.com/wasserth/TotalSegmentator/releases/download/v2.0.0-weights/Dataset297_TotalSegmentator_total_3mm_1559subj.zip"
SHA256 = "0baa2c8de2975600eb31801dd5c1825cd2b356f794498659cf3348714c073394"
CACHE_DIR = Path("D:/dev-cache/totalseg") if Path("D:/").exists() else Path.home() / ".cache" / "totalseg"
OUT = Path(__file__).resolve().parents[2] / "out"
NAME = "lobes-totalseg-v2"
# the order is the label order the page reads: 1..6
KEEP = ("lung_upper_lobe_left", "lung_lower_lobe_left", "lung_upper_lobe_right", "lung_middle_lobe_right", "lung_lower_lobe_right", "trachea")


def sha256_of(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def fetch_zip(url: str, sha256: str, path: Path) -> Path:
    """An official release file, checked against its pinned hash before it gets the name that is read."""
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        partial = path.with_suffix(".part")
        with urllib.request.urlopen(url, timeout=60) as response, partial.open("wb") as out:
            shutil.copyfileobj(response, out)
        if (digest := sha256_of(partial)) != sha256:
            partial.unlink()
            raise RuntimeError(f"{url}: SHA-256 {digest} does not match the pinned {sha256}")
        partial.replace(path)
    elif (digest := sha256_of(path)) != sha256:
        path.unlink()
        raise RuntimeError(f"{path}: SHA-256 {digest} did not match the pinned {sha256}; the file is removed")
    return path


def weights_zip() -> Path:
    return fetch_zip(URL, SHA256, CACHE_DIR / "Dataset297.zip")


class SevenClasses(nn.Module):
    """Channel 0 is the largest of every class not kept, so that argmax over 7 channels still says "something else"."""

    def __init__(self, net: nn.Module, keep: list[int], chunk: int = 8):
        super().__init__()
        self.net = net
        last = net.decoder.seg_layers[-1]
        net.decoder.seg_layers[-1] = nn.Identity()
        rest = [i for i in range(last.out_channels) if i not in keep]

        def part(channels):
            m = nn.Conv3d(last.in_channels, len(channels), 1)
            m.weight.data = last.weight.data[channels].clone()
            m.bias.data = last.bias.data[channels].clone()
            return m

        self.kept = part(keep)
        self.rest = nn.ModuleList([part(rest[i : i + chunk]) for i in range(0, len(rest), chunk)])

    def forward(self, x):
        features = self.net(x)
        other = None
        for m in self.rest:
            v = m(features).amax(1, keepdim=True)
            other = v if other is None else torch.maximum(other, v)
        return torch.cat([other, self.kept(features)], 1)


def load_model(folder: Path) -> nn.Module:
    plans = json.loads((folder / "plans.json").read_text(encoding="utf-8"))
    labels = json.loads((folder / "dataset.json").read_text(encoding="utf-8"))["labels"]
    c = plans["configurations"]["3d_fullres"]
    kernels = c["conv_kernel_sizes"]
    features = [min(c["UNet_base_num_features"] * 2**i, c["unet_max_num_features"]) for i in range(len(kernels))]
    net = PlainConvUNet(
        1, len(kernels), features, nn.Conv3d, kernels, c["pool_op_kernel_sizes"], c["n_conv_per_stage_encoder"],
        len(labels), c["n_conv_per_stage_decoder"], conv_bias=True, norm_op=nn.InstanceNorm3d,
        norm_op_kwargs={"eps": 1e-5, "affine": True}, nonlin=nn.LeakyReLU, nonlin_kwargs={"inplace": True},
        deep_supervision=False,
    )
    # nothing but tensors and numpy numbers is ever unpickled
    scalar = numpy.core.multiarray.scalar
    torch.serialization.add_safe_globals([scalar, (scalar, "numpy.core.multiarray.scalar"), np.dtype] + [type(np.dtype(t)) for t in ("f4", "f8", "i8")])
    state = torch.load(folder / "checkpoint_final.pth", map_location="cpu", weights_only=True)
    weights = {k.replace("_orig_mod.", ""): v for k, v in state["network_weights"].items()}
    result = net.load_state_dict(weights, strict=False)
    if result.missing_keys or result.unexpected_keys:
        raise RuntimeError(f"weights do not fit: missing {result.missing_keys[:4]}, unexpected {result.unexpected_keys[:4]}")
    return SevenClasses(net, [labels[k] for k in KEEP]).eval()


def to_fp16(path: str):
    """FP16 weights and work, FP32 input and output. The default list keeps Max in FP32, which would send every
    ReduceMax of the "other" channel back and forth."""
    blocked = [op for op in float16.DEFAULT_OP_BLOCK_LIST if op != "Max"]
    return float16.convert_float_to_float16(onnx.load(path), keep_io_types=True, op_block_list=blocked)


def export(out: Path = OUT) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{NAME}.onnx"
    source = weights_zip()
    with tempfile.TemporaryDirectory(dir=CACHE_DIR) as tmp, zipfile.ZipFile(source) as archive:
        # only the three files that are read, each to a name chosen here
        for wanted in ("plans.json", "dataset.json", "checkpoint_final.pth"):
            member = next(n for n in archive.namelist() if n.rsplit("/", 1)[-1] == wanted and "3d_fullres" in n)
            (Path(tmp) / wanted).write_bytes(archive.read(member))
        net = rewrite(load_model(Path(tmp)))
        axes = {n: {2: "d", 3: "h", 4: "w"} for n in ("input", "output")}
        torch.onnx.export(
            net, torch.zeros(1, 1, 32, 48, 64), str(path), opset_version=17,
            input_names=["input"], output_names=["output"], dynamic_axes=axes, dynamo=False,
        )
    onnx.save(to_fp16(str(path)), str(path))
    data = path.read_bytes()
    meta = {"sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data)}
    (out / f"{NAME}.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8", newline="\n")
    return meta


if __name__ == "__main__":
    torch.set_num_threads(3)
    print(json.dumps(export(), indent=2))
