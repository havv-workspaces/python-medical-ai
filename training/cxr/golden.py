"""Golden files: the pixels the browser gets, and what Python computes from them.

    uv run python -m cxr.golden [image ...]     (from training/; the synthetic case is always written)
"""

import json
import sys
from pathlib import Path

import numpy as np
import skimage.io
import torch
import torchxrayvision as xrv

from cxr.export import OUT, CxrExport, Loaded, load_model


def synthetic_rgba(width: int = 1000, height: int = 700) -> np.ndarray:
    """A grey gradient with a fine pattern on top, so a wrong resize filter changes the values."""
    y, x = np.mgrid[0:height, 0:width]
    grey = (x * 200 // (width - 1) + y * 200 // (height - 1)) // 2 + (x * 7 + y * 13) % 56
    rgba = np.full((height, width, 4), 255, dtype=np.uint8)
    rgba[..., :3] = grey.astype(np.uint8)[..., None]
    return rgba


def load_rgba(path: Path) -> np.ndarray:
    img = skimage.io.imread(str(path))
    rgba = np.full((*img.shape[:2], 4), 255, dtype=np.uint8)
    rgba[..., :3] = img[..., None] if img.ndim == 2 else img[..., :3]
    return rgba


def prepare(rgba: np.ndarray) -> np.ndarray:
    """As in the library README: drop alpha, normalize, grey, centre crop, resize (skimage)."""
    img = xrv.datasets.normalize(rgba[..., :3], 255).mean(2)[None, ...]
    img = xrv.datasets.XRayCenterCrop()(img)
    img = xrv.datasets.XRayResizer(224)(img)
    return img[None, ...].astype(np.float32)


def scores(logits: np.ndarray, thresholds: list[float]) -> np.ndarray:
    """The library's operating-point normalisation: the threshold maps to 0.5."""
    p = torch.sigmoid(torch.from_numpy(np.asarray(logits, dtype=np.float32))[None, :])
    t = torch.tensor(thresholds, dtype=torch.float32)[None, :]
    return xrv.models.op_norm(p, t)[0].numpy()


def write_golden(out: Path, loaded: Loaded, images: dict[str, np.ndarray]) -> None:
    out.mkdir(parents=True, exist_ok=True)
    wrapped = CxrExport(loaded.model).eval()
    for name, rgba in images.items():
        x = prepare(rgba)
        with torch.no_grad():
            y = wrapped(torch.from_numpy(x))[0].numpy().astype(np.float32)
        height, width = rgba.shape[:2]
        rgba.tofile(out / f"{name}.rgba.bin")
        x.astype("<f4").tofile(out / f"{name}.input.bin")
        y.astype("<f4").tofile(out / f"{name}.output.bin")
        meta = {"width": width, "height": height, "scores": [float(s) for s in scores(y[:18], loaded.thresholds)]}
        (out / f"{name}.json").write_text(json.dumps(meta) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    paths = [Path(a) for a in sys.argv[1:]]
    write_golden(OUT / "golden", load_model(), {"synthetic": synthetic_rgba()} | {p.stem: load_rgba(p) for p in paths})
