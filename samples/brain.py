"""Builds the sample brain MRI the web app serves: one case of the Medical Segmentation Decathlon (Task01, CC BY-SA 4.0),
its four sequences split into four files.

    uv run python samples/brain.py <imagesTr-BRATS_145.nii.gz> out/samples
"""

import sys
from pathlib import Path

import nibabel as nib
import numpy as np

from make import write

# the order the sequences have in the Decathlon file
ORDER = ("flair", "t1", "t1c", "t2")


def main(source, out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    image = nib.load(source)
    data = np.asarray(image.dataobj)
    if data.ndim != 4 or data.shape[3] != len(ORDER):
        raise ValueError(f"expected {len(ORDER)} sequences, got {data.shape}")
    for i, name in enumerate(ORDER):
        channel = np.rint(data[..., i])
        if channel.min() < -32768 or channel.max() > 32767:
            raise ValueError(f"{name}: does not fit 16 bits")
        write(out / f"brain-{name}.nii.gz", channel.astype(np.int16), image.affine)


if __name__ == "__main__":
    main(*sys.argv[1:])
