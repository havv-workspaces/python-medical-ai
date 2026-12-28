"""The bone fracture model as shipped (FP16): the threshold from validation, then the test split, once.

    FRAC_ZIP=<FracAtlas.zip> python -m bone.evaluate <densenet121-v2.onnx>        (in training/)

Writes out/bone-fracture.onnx, out/bone-fracture.json and, for the web's parity test, out/bone/. Refuses to run when
the test split has been scored.
"""

import hashlib
import json
import sys
import warnings
import zipfile
import os
from pathlib import Path

import numpy as np
from PIL import Image

from bone import train

OUT = Path(__file__).resolve().parents[2] / "out"
SIZE = 224


def auroc_ci(y, p, patients, n: int = 2000, seed: int = 0) -> tuple[float, float, float]:
    """AUROC with a 95% interval from resampling patients, not films."""
    rng = np.random.default_rng(seed)
    films = [np.nonzero(patients == who)[0] for who in np.unique(patients)]
    values = []
    while len(values) < n:
        pick = np.concatenate([films[i] for i in rng.integers(0, len(films), len(films))])
        if 0 < y[pick].sum() < len(pick):
            values.append(train.auroc(y[pick], p[pick]))
    low, high = np.percentile(values, [2.5, 97.5])
    return train.auroc(y, p), float(low), float(high)


def wilson(hits: int, of: int) -> tuple[float, float]:
    z, q = 1.96, hits / of
    centre, half = q + z * z / (2 * of), z * np.sqrt(q * (1 - q) / of + z * z / (4 * of * of))
    return float((centre - half) / (1 + z * z / of)), float((centre + half) / (1 + z * z / of))


def pick_threshold(y, p) -> float:
    """The highest cut that still finds nine fractures in ten."""
    positives = np.sort(p[y == 1])
    return float(positives[int(np.floor(0.10 * len(positives)))])


def shown(low: float) -> bool:
    """The class goes on the page only from this lower bound of the test AUROC."""
    return low >= 0.80


def guard(record: Path) -> None:
    if record.exists():
        raise SystemExit(f"{record} exists: the test split has been scored, and is scored once")


def main(source: Path) -> None:
    import onnx
    import onnxruntime as ort
    from onnxconverter_common import float16

    record, model = OUT / "bone-fracture.json", OUT / "bone-fracture.onnx"
    guard(record)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        onnx.save(float16.convert_float_to_float16(onnx.load(str(source)), keep_io_types=True), str(model))
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    session = ort.InferenceSession(str(model), options, providers=["CPUExecutionProvider"])

    def score(part):
        rows = [session.run(None, {"input": ((np.asarray(im.resize((SIZE, SIZE), Image.BILINEAR), np.float32) / 255 - 0.449) / 0.226)[None, None]})[0][0] for _, _, im in part]
        outputs = np.array(rows)
        return np.array([label for _, label, _ in part]), 1 / (1 + np.exp(-outputs[:, 0].astype(np.float64))), outputs[:, 1:]

    items, _ = train.load()
    patient = dict(zip([name for name, _, _ in items], train.clusters(items)))
    parts, _ = train.split(items)
    y, p, _ = score(parts["val"])
    cut = pick_threshold(y, p)
    validation = {"sensitivity": float((p[y == 1] >= cut).mean()), "specificity": float((p[y == 0] < cut).mean()), "auroc": train.auroc(y, p)}

    y, p, maps = score(parts["test"])
    auc, low, high = auroc_ci(y, p, np.array([patient[name] for name, _, _ in parts["test"]]))
    found, passed = int((p[y == 1] >= cut).sum()), int((p[y == 0] < cut).sum())
    z = zipfile.ZipFile(os.environ["FRAC_ZIP"])
    peak = touch = 0
    for (name, label, _), row in zip(parts["test"], maps):
        if not label:
            continue
        box = np.asarray(train.boxes(z, name).resize((SIZE, SIZE), Image.NEAREST)) > 127
        big = np.asarray(Image.fromarray(np.maximum(row.reshape(train.GRID, train.GRID), 0).astype(np.float32)).resize((SIZE, SIZE), Image.BICUBIC))
        peak += bool(box[np.unravel_index(big.argmax(), big.shape)])
        touch += bool((box & (big >= 0.7 * big.max())).any())
    n_pos, n_neg = int(y.sum()), int((y == 0).sum())
    result = {
        "id": "bone-fracture", "data": "FracAtlas", "bytes": model.stat().st_size, "sha256": hashlib.sha256(model.read_bytes()).hexdigest(),
        "threshold": cut, "validation": validation,
        "test": {"n_pos": n_pos, "n_neg": n_neg, "auroc": auc, "low": low, "high": high,
                 "found": found, "sensitivity": found / n_pos, "sensitivity_ci": wilson(found, n_pos),
                 "specificity": passed / n_neg, "specificity_ci": wilson(passed, n_neg), "false_alarms": n_neg - passed,
                 "peak_in_box": peak, "outline_touches_box": touch},
        "shown": shown(low),
    }
    record.write_text(json.dumps(result, indent=1))
    print(json.dumps(result, indent=1))

    # two validation films as published, and their scores, for the web's parity test
    (OUT / "bone").mkdir(exist_ok=True)
    parity = {}
    for kind, label in (("fractured", 1), ("clear", 0)):
        item = min((it for it in parts["val"] if it[1] == label), key=lambda it: it[0])
        inside = next(n for n in z.namelist() if n.startswith("FracAtlas/images/") and n.endswith("/" + item[0]))
        (OUT / "bone" / f"{kind}.jpg").write_bytes(z.read(inside))
        q = float(score([item])[1][0])
        parity[kind] = q / (2 * cut) if q < cut else 1 - (1 - q) / (2 * (1 - cut))
    (OUT / "bone" / "scores.json").write_text(json.dumps(parity))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
