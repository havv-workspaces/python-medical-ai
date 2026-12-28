"""Pictures for the "is this the right kind of film" model, kept only as 256x256 grey thumbnails (padded to a square).

    python -m gate.fetch nih <folder> <images_0NN.tar.gz file id at NIH's Box> <part> <patients>
    python -m gate.fetch openimages <folder> <count>

- NIH ChestX-ray14 (https://nihcc.app.box.com/v/ChestXray-NIHCC): "The usage of the data set is unrestricted" (its FAQ),
  with a link, an acknowledgement of the NIH Clinical Center and a citation of Wang et al., CVPR 2017. The archive is read as a
  stream and left as soon as there are enough patients; one film per patient.
- Open Images V7, validation images: listed as CC BY 2.0 by their authors, which Google does not warrant. For training only,
  never published. Who made each picture is in openimages.csv.
"""

import csv
import io
import random
import sys
import tarfile
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PIL import Image

NIH = "https://nihcc.app.box.com/index.php?rm=box_download_shared_file&vanity_name=ChestXray-NIHCC&file_id="
LIST = "https://storage.googleapis.com/openimages/2018_04/validation/validation-images-with-rotation.csv"
PICTURE = "https://s3.amazonaws.com/open-images-dataset/validation/{}.jpg"


def thumbnail(data: bytes) -> Image.Image:
    image = Image.open(io.BytesIO(data)).convert("L")
    side = max(image.size)
    square = Image.new("L", (side, side), 0)
    square.paste(image, ((side - image.width) // 2, (side - image.height) // 2))
    return square.resize((256, 256), Image.BILINEAR)


def get(url: str):
    return urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"}), timeout=60)


def nih(folder: Path, file_id: str, part: str, patients: int) -> None:
    out = folder / "chest"
    out.mkdir(parents=True, exist_ok=True)
    seen = set()
    with get(NIH + file_id) as stream, tarfile.open(fileobj=stream, mode="r|gz") as archive:
        for member in archive:
            name = Path(member.name).name
            who = name.split("_")[0]
            if not name.endswith(".png") or who in seen:
                continue
            seen.add(who)
            thumbnail(archive.extractfile(member).read()).save(out / f"{part}_{name}")
            if len(seen) % 100 == 0:
                print(part, len(seen), flush=True)
            if len(seen) >= patients:
                break


def openimages(folder: Path, count: int) -> None:
    out = folder / "openimages"
    out.mkdir(parents=True, exist_ok=True)
    with get(LIST) as response:
        rows = [r for r in csv.DictReader(io.TextIOWrapper(response, encoding="utf-8")) if r["License"].endswith("/by/2.0/")]
    random.Random(0).shuffle(rows)

    def one(row):
        try:
            with get(PICTURE.format(row["ImageID"])) as response:
                thumbnail(response.read()).save(out / f"{row['ImageID']}.png")
            return row
        except OSError:
            return None

    with ThreadPoolExecutor(12) as pool:
        kept = [row for row in pool.map(one, rows[:count]) if row]
    with open(folder / "openimages.csv", "w", newline="", encoding="utf-8") as target:
        writer = csv.DictWriter(target, ["ImageID", "OriginalLandingURL", "License", "Author"], extrasaction="ignore")
        writer.writeheader()
        writer.writerows(kept)
    print("open images", len(kept), flush=True)


if __name__ == "__main__":
    kind, folder, *rest = sys.argv[1:]
    if kind == "nih":
        nih(Path(folder), rest[0], rest[1], int(rest[2]))
    else:
        openimages(Path(folder), int(rest[0]))
