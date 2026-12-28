import json
import random

import numpy as np
import pytest
from PIL import Image

from gate import train


def test_the_split_is_stable_and_whole():
    names = [f"p{i}" for i in range(1000)]
    parts = train.split(names)
    assert parts == train.split(names)
    assert sorted(sum(parts.values(), [])) == sorted(names)
    assert [len(parts[k]) for k in ("train", "val", "test")] == [700, 150, 150]


def test_the_padding_says_nothing_about_the_kind():
    # chest films come square and bone films tall: any film may be shown to the model in any shape
    film = Image.fromarray(np.full((256, 256), 200, np.uint8))
    random.seed(0)
    wide = tall = 0
    for _ in range(40):
        a = np.asarray(train.reshape(film)) > 0
        rows, cols = a.any(1).sum(), a.any(0).sum()
        wide += rows < cols
        tall += cols < rows
    assert wide > 5 and tall > 5


def test_the_black_around_a_film_is_found():
    a = np.zeros((256, 256), np.uint8)
    a[:, 60:200] = 90
    assert train.content(Image.fromarray(a)).size == (140, 256)
    assert train.content(Image.fromarray(np.zeros((256, 256), np.uint8))).size == (256, 256)


def test_the_test_pictures_are_judged_once(tmp_path):
    (tmp_path / "film-kind.json").write_text(json.dumps({}))
    with pytest.raises(SystemExit):
        train.guard(tmp_path / "film-kind.json")
