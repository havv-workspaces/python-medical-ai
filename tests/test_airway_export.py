"""The download is checked before it is kept, and the head says how much more "airway" than anything else."""

import numpy as np
import pytest
import torch

from airway import export


def logits(*values):
    return torch.tensor(values, dtype=torch.float32).reshape(1, len(values), 1, 1, 1)


def test_margin_head():
    head = export.Margin()
    assert head(logits(1, 5, 2, 0, 3)).flatten().tolist() == [2.0]
    assert head(logits(4, 1, 0, 0, 0)).flatten().tolist() == [-3.0]


def test_a_download_with_the_wrong_hash_is_not_kept(tmp_path, monkeypatch):
    served = tmp_path / "served.zip"
    served.write_bytes(b"<html>proxy error</html>")
    monkeypatch.setattr(export, "URL", served.as_uri())
    monkeypatch.setattr(export, "CACHE_DIR", tmp_path / "cache")
    with pytest.raises(RuntimeError, match="SHA-256"):
        export.weights_zip()
    assert list((tmp_path / "cache").iterdir()) == []


def test_the_exported_answer_may_be_rounded_but_never_changes_side():
    want = np.array([-40.0, -0.3, 6.0])
    assert export.difference(want + 0.19, want) == pytest.approx(0.19)
    with pytest.raises(RuntimeError, match="differently"):
        export.difference(want + 0.6, want)
    with pytest.raises(RuntimeError, match="differently"):
        export.difference(want + 0.4, want)
    with pytest.raises(RuntimeError, match="differently"):
        export.difference(np.array([np.nan, -0.3, 6.0]), want)
