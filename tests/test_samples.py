import gzip

import nibabel as nib
import numpy as np
import pydicom
import pytest
from pydicom.dataset import Dataset, FileMetaDataset
from pydicom.uid import ExplicitVRLittleEndian

import make

FIRST = (-10.0, -20.0, 30.0)  # LPS of the first voxel
SPACING = (2.0, 3.0)  # rows (y), columns (x)
STEP = 5.0


def series(folder):
    """Four 6x8 slices, stored in reverse file order; 1000 HU at column 2, row 1, slice 3."""
    for z in range(4):
        pixels = np.full((6, 8), 1024, np.uint16)
        if z == 3:
            pixels[1, 2] = 2024
        d = Dataset()
        d.file_meta = FileMetaDataset()
        d.file_meta.TransferSyntaxUID = ExplicitVRLittleEndian
        d.file_meta.MediaStorageSOPClassUID = "1.2.840.10008.5.1.4.1.1.2"
        d.file_meta.MediaStorageSOPInstanceUID = f"1.2.3.{z + 1}"
        d.SeriesInstanceUID = "1.2.4"
        d.Rows, d.Columns = pixels.shape
        d.SamplesPerPixel, d.PhotometricInterpretation = 1, "MONOCHROME2"
        d.BitsAllocated, d.BitsStored, d.HighBit, d.PixelRepresentation = 16, 16, 15, 0
        d.RescaleSlope, d.RescaleIntercept = 1, -1024
        d.PixelSpacing = list(SPACING)
        d.ImageOrientationPatient = [1, 0, 0, 0, 1, 0]
        d.ImagePositionPatient = [FIRST[0], FIRST[1], FIRST[2] + z * STEP]
        d.PatientName = "SYNTHETIC"
        d.PixelData = pixels.tobytes()
        pydicom.dcmwrite(folder / f"{4 - z}.dcm", d, enforce_file_format=True)
    return folder


def world(affine, ijk):
    return (affine @ [*ijk, 1])[:3]


def test_affine_puts_a_voxel_at_its_dicom_position(tmp_path):
    volume, affine = make.load_dicom(series(tmp_path))
    assert volume.shape == (8, 6, 4) and volume.dtype == np.int16
    assert volume[2, 1, 3] == 1000 and volume[0, 0, 0] == 0
    lps = (FIRST[0] + 2 * SPACING[1], FIRST[1] + 1 * SPACING[0], FIRST[2] + 3 * STEP)
    np.testing.assert_allclose(world(affine, (2, 1, 3)), (-lps[0], -lps[1], lps[2]))


def test_halving_moves_the_origin_by_half_a_voxel(tmp_path):
    volume, affine = make.load_dicom(series(tmp_path))
    small, moved = make.halve_xy(volume, affine)
    assert small.shape == (4, 3, 4)
    assert small[1, 0, 3] == 250  # one 1000 among four
    np.testing.assert_allclose(world(moved, (0, 0, 0)), (world(affine, (0, 0, 0)) + world(affine, (1, 1, 0))) / 2)
    np.testing.assert_allclose(world(moved, (1, 1, 1)) - world(moved, (0, 0, 0)), world(affine, (2, 2, 1)) - world(affine, (0, 0, 0)))


def test_resample_keeps_positions():
    volume = np.zeros((9, 9, 9), np.int16)
    volume[4:, :, :] = 100
    affine = np.diag([1.0, 1.0, 1.0, 1.0])
    affine[:3, 3] = (7, 8, 9)
    small, moved = make.resample(volume, affine, 2.0)
    assert small.shape == (5, 5, 5)
    np.testing.assert_allclose(world(moved, (0, 0, 0)), (7, 8, 9))
    np.testing.assert_allclose(world(moved, (1, 1, 1)), (9, 10, 11))
    assert list(small[:, 0, 0]) == [0, 0, 100, 100, 100]


def test_the_same_input_writes_the_same_bytes(tmp_path):
    volume, affine = make.load_dicom(series(tmp_path))
    make.write(tmp_path / "a.nii.gz", volume, affine)
    make.write(tmp_path / "b.nii.gz", volume, affine)
    first = (tmp_path / "a.nii.gz").read_bytes()
    assert first == (tmp_path / "b.nii.gz").read_bytes()
    assert first[4:8] == bytes(4)  # no time stamp
    assert first[9] == 255  # the "operating system" byte of gzip differs between platforms
    assert b"SYNTHETIC" not in gzip.decompress(first)
    back = nib.load(tmp_path / "a.nii.gz")
    assert back.header["sform_code"] > 0 and back.get_data_dtype() == np.int16
    assert back.header.get_xyzt_units()[0] == "mm"
    np.testing.assert_allclose(back.affine, affine)
    np.testing.assert_array_equal(np.asarray(back.dataobj), volume)


def test_a_folder_with_a_hole_or_two_series_is_refused(tmp_path):
    holed = tmp_path / "holed"
    holed.mkdir()
    (series(holed) / "3.dcm").unlink()  # the second slice
    with pytest.raises(ValueError, match="evenly spaced"):
        make.load_dicom(holed)
    mixed = tmp_path / "mixed"
    mixed.mkdir()
    other = pydicom.dcmread(series(mixed) / "1.dcm")
    other.SeriesInstanceUID = "1.2.9"
    pydicom.dcmwrite(mixed / "1.dcm", other)
    with pytest.raises(ValueError, match="one series"):
        make.load_dicom(mixed)
