import json

import numpy as np
import pytest

from bone import evaluate


def test_the_interval_holds_the_auroc_and_resamples_patients():
    y = np.array([0, 0, 1, 1])
    p = np.array([0.1, 0.4, 0.35, 0.8])
    auc, low, high = evaluate.auroc_ci(y, p, np.array(["a", "b", "c", "d"]), n=200)
    assert auc == 0.75 and low <= auc <= high
    # every film of a patient comes along: two patients, each with both answers, leave nothing to vary but the mix
    auc, low, high = evaluate.auroc_ci(np.array([0, 1, 0, 1]), np.array([0.1, 0.9, 0.1, 0.9]), np.array(["a", "a", "b", "b"]), n=50)
    assert (auc, low, high) == (1.0, 1.0, 1.0)


def test_the_cut_finds_nine_in_ten():
    y = np.array([1] * 10 + [0] * 5)
    p = np.array([0.05, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.01, 0.1, 0.25, 0.3, 0.6])
    cut = evaluate.pick_threshold(y, p)
    assert cut == 0.2 and (p[y == 1] >= cut).mean() == 0.9


def test_shown_only_from_a_lower_bound_of_080():
    assert evaluate.shown(0.80) and not evaluate.shown(0.7999)


def test_the_test_set_is_scored_once(tmp_path):
    target = tmp_path / "bone-fracture.json"
    evaluate.guard(target)
    target.write_text(json.dumps({"test": {}}))
    with pytest.raises(SystemExit):
        evaluate.guard(target)
