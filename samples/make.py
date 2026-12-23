"""Builds the two sample CTs the web app serves.

    uv run python samples/make.py <samples folder> out/samples

The folder holds totalseg/s1100/ct.nii.gz (CC BY 4.0) and lidc-0001-ct/dcm (CC BY 3.0). Output: int16 HU
NIfTI, gzip without a time stamp or platform byte, header text fields empty. The same input gives the same
bytes with the same zlib; another zlib build may compress differently, and then samples.lock is pinned again.
"""

import gzip
import sys
from pathlib import Path

import nibabel as nib
import numpy as np
import pydicom
from scipy.ndimage import map_coordinates

LPS_TO_RAS = np.diag([-1.0, -1.0, 1.0, 1.0])


def load_dicom(folder):
    """(columns, rows, slices) HU clipped to -1024..3071, and the voxel to RAS affine from the tags."""
    slices = [pydicom.dcmread(path) for path in Path(folder).glob("*.dcm")]
    if len({s.SeriesInstanceUID for s in slices}) != 1:
        raise ValueError(f"{folder}: expected the files of one series")
    orientation = np.array(slices[0].ImageOrientationPatient, float)
    along_row, along_column = orientation[:3], orientation[3:]
    normal = np.cross(along_row, along_column)
    position = lambda s: np.array(s.ImagePositionPatient, float)
    slices.sort(key=lambda s: float(position(s) @ normal))
    steps = np.diff([position(s) @ normal for s in slices])
    if not np.allclose(steps, steps.mean(), rtol=0.01):
        raise ValueError(f"{folder}: slices are not evenly spaced (missing slices?)")
    volume = np.stack([s.pixel_array.T * float(s.RescaleSlope) + float(s.RescaleIntercept) for s in slices], -1)
    row_spacing, column_spacing = map(float, slices[0].PixelSpacing)
    lps = np.eye(4)
    lps[:3, 0] = along_row * column_spacing
    lps[:3, 1] = along_column * row_spacing
    lps[:3, 2] = (position(slices[-1]) - position(slices[0])) / (len(slices) - 1)
    lps[:3, 3] = position(slices[0])
    return np.rint(volume).clip(-1024, 3071).astype(np.int16), LPS_TO_RAS @ lps


def halve_xy(volume, affine):
    """Mean of 2x2 in the slice plane; the new first voxel sits between the four old ones."""
    x, y, z = volume.shape
    blocks = volume[: x // 2 * 2, : y // 2 * 2].reshape(x // 2, 2, y // 2, 2, z)
    moved = affine.copy()
    moved[:3, 3] = (affine @ [0.5, 0.5, 0, 1])[:3]
    moved[:3, :2] *= 2
    return np.rint(blocks.mean((1, 3))).astype(np.int16), moved


def resample(volume, affine, mm):
    """Linear resample to cubic voxels of `mm`; the first voxel keeps its place."""
    old = np.linalg.norm(affine[:3, :3], axis=0)
    shape = [int((n - 1) * step / mm) + 1 for n, step in zip(volume.shape, old)]
    grid = np.meshgrid(*[np.arange(n) * mm / step for n, step in zip(shape, old)], indexing="ij", sparse=False)
    out = map_coordinates(volume.astype(np.float32), grid, order=1, mode="nearest")
    moved = affine.copy()
    moved[:3, :3] *= mm / old
    return np.rint(out).astype(np.int16), moved


def write(path, volume, affine):
    image = nib.Nifti1Image(volume, affine)
    image.set_sform(affine, code=1)
    image.set_qform(affine, code=1)
    image.header.set_xyzt_units("mm")
    packed = bytearray(gzip.compress(image.to_bytes(), 9, mtime=0))
    packed[9] = 255  # "operating system: unknown", the same everywhere
    Path(path).write_bytes(packed)


def main(source, out):
    source, out = Path(source), Path(out)
    out.mkdir(parents=True, exist_ok=True)

    total = nib.load(source / "totalseg" / "s1100" / "ct.nii.gz")
    volume = np.asarray(total.dataobj)
    if volume.dtype != np.int16:
        raise SystemExit(f"s1100: expected int16 HU, got {volume.dtype}")
    lidc = halve_xy(*load_dicom(source / "lidc-0001-ct" / "dcm"))

    for name, (data, affine) in {
        "ct-s1100": (volume, total.affine),
        "ct-s1100-2mm": resample(volume, total.affine, 2.0),
        "ct-lidc-0001": lidc,
    }.items():
        path = out / f"{name}.nii.gz"
        write(path, data, affine)
        print(name, data.shape, data.size, f"{path.stat().st_size / 2**20:.1f} MiB")


if __name__ == "__main__":
    main(*sys.argv[1:3])
