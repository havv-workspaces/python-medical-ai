import hashlib

import numpy as np
import pytest
import torch

from cxr import export, golden


@pytest.fixture(scope="module")
def loaded():
    return export.load_model()


@pytest.fixture(scope="module")
def synthetic_input():
    return torch.from_numpy(golden.prepare(golden.synthetic_rgba()))


def test_logits_match_library(loaded, synthetic_input):
    model = loaded.model
    with torch.no_grad():
        got = export.CxrExport(model).eval()(synthetic_input)[:, :18]
        want = model(synthetic_input)
    assert float((got - want).abs().max()) < 1e-5


def test_output_shape_is_1x900(loaded, synthetic_input):
    with torch.no_grad():
        out = export.CxrExport(loaded.model).eval()(synthetic_input)
    assert tuple(out.shape) == (1, 900)


def test_scores_match_library_op_norm(loaded, synthetic_input):
    import torchxrayvision as xrv

    library = xrv.models.DenseNet(weights=export.WEIGHTS, cache_dir=export.CACHE_DIR).eval()
    with torch.no_grad():
        want = library(synthetic_input)[0].numpy()
        logits = loaded.model(synthetic_input)[0].numpy()
    got = golden.scores(logits, loaded.thresholds)
    assert np.abs(got - want).max() < 1e-6


def test_golden_is_deterministic(loaded, tmp_path):
    digests = []
    for run in ("a", "b"):
        out = tmp_path / run
        golden.write_golden(out, loaded, {"synthetic": golden.synthetic_rgba()})
        digests.append({p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(out.iterdir())})
    assert digests[0] == digests[1]
    assert sorted(digests[0]) == ["synthetic.input.bin", "synthetic.json", "synthetic.output.bin", "synthetic.rgba.bin"]
