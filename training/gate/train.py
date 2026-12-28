"""Is this a chest film, a bone film, or something else? A small MobileNetV2, so that a score is not shown for the wrong kind.

    FRAC_ZIP=<FracAtlas.zip> python -m gate.train <folder of gate.fetch> <BRISC folder>        (in training/)

Grey only: both sections refuse a coloured picture before this. Writes out/film-kind.onnx (FP16) and out/film-kind.json;
refuses to run once the test pictures have been judged. About ten minutes on four threads.
"""

import hashlib
import json
import random
import sys
import time
import warnings
from pathlib import Path

import numpy as np
from PIL import Image

KINDS = ["chest", "bone", "other"]
SIZE, SEED, EPOCHS, BATCH = 224, 0, 3, 16
# the first blocks keep their ImageNet weights: less memory (3 GB is the limit here) and less time
FROZEN = 7
OUT = Path(__file__).resolve().parents[2] / "out"


def split(names: list) -> dict[str, list]:
    order = sorted(names)
    random.Random(SEED).shuffle(order)
    a, b = round(len(order) * 0.70), round(len(order) * 0.85)
    return {"train": order[:a], "val": order[a:b], "test": order[b:]}


def content(image: Image.Image) -> Image.Image:
    """The picture without the black it was padded with."""
    a = np.asarray(image) > 4
    rows, cols = np.nonzero(a.mean(1) > 0.02)[0], np.nonzero(a.mean(0) > 0.02)[0]
    if len(rows) < 32 or len(cols) < 32:
        return image
    return image.crop((int(cols[0]), int(rows[0]), int(cols[-1]) + 1, int(rows[-1]) + 1))


def pad(image: Image.Image) -> Image.Image:
    side = max(image.size)
    square = Image.new("L", (side, side), 0)
    square.paste(image, ((side - image.width) // 2, (side - image.height) // 2))
    return square


def reshape(image: Image.Image) -> Image.Image:
    """Cut to a random shape and padded again: NIH's films are square and FracAtlas's tall, and that must not tell them apart."""
    image = content(image)
    w, h = image.size
    want = random.uniform(0.7, 1.4)
    cw, ch = (w, min(h, round(w / want))) if w / h < want else (min(w, round(h * want)), h)
    keep = random.uniform(0.88, 1.0)
    cw, ch = max(32, int(cw * keep)), max(32, int(ch * keep))
    x, y = random.randint(0, w - cw) if w > cw else 0, random.randint(0, h - ch) if h > ch else 0
    return pad(image.crop((x, y, x + cw, y + ch)))


def tensor(image: Image.Image) -> np.ndarray:
    return ((np.asarray(image.resize((SIZE, SIZE), Image.BILINEAR), np.float32) / 255 - 0.449) / 0.226)[None]


def guard(record: Path) -> None:
    if record.exists():
        raise SystemExit(f"{record} exists: the test pictures have been judged, and are judged once")


def load(folder: Path, brisc: Path) -> dict[str, list]:
    """{part: [(256x256 grey, kind, source)]}. Bone keeps the fracture model's own split."""
    from bone import train as bone

    parts = {"train": [], "val": [], "test": []}
    items, _ = bone.load()
    for part, films in bone.split(items)[0].items():
        random.Random(SEED).shuffle(films)
        parts[part] += [(image, 1, "fracatlas") for _, _, image in films[:1600]]
    # one film per patient, so a split by file is a split by patient, once a patient seen in both archives counts once
    chest = {p.name.split("_")[1]: p for p in sorted((folder / "chest").glob("*.png"))}
    slices = sorted(p for p in brisc.rglob("*.jpg") if "classification_task" in p.parts)
    random.Random(SEED).shuffle(slices)
    sources = [("nih", 0, chest), ("open images", 2, {p.stem: p for p in (folder / "openimages").glob("*.png")}), ("brisc", 2, {p.stem: p for p in slices[:600]})]
    for source, kind, files in sources:
        for part, names in split(list(files)).items():
            for name in names:
                with Image.open(files[name]) as image:
                    grey = image.convert("L")
                parts[part].append((grey if grey.size == (256, 256) else pad(grey).resize((256, 256), Image.BILINEAR), kind, source))
    return parts


def main(folder: Path, brisc: Path) -> None:
    import onnx
    import onnxruntime as ort
    import torch
    import torchvision
    from onnxconverter_common import float16
    from torch import nn

    record, model_file = OUT / "film-kind.json", OUT / "film-kind.onnx"
    guard(record)
    torch.set_num_threads(4)
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    parts = load(folder, brisc)
    counts = {part: {source: sum(s == source for _, _, s in items) for source in ("nih", "fracatlas", "open images", "brisc")} for part, items in parts.items()}
    print(json.dumps(counts), flush=True)

    class Kind(nn.Module):
        def __init__(self):
            super().__init__()
            net = torchvision.models.mobilenet_v2(weights=torchvision.models.MobileNet_V2_Weights.IMAGENET1K_V2)
            self.features, self.head = net.features, nn.Linear(net.last_channel, len(KINDS))

        def forward(self, x):
            x = x.repeat(1, 3, 1, 1)
            with torch.no_grad():
                x = self.features[:FROZEN](x)
            return self.head(self.features[FROZEN:](x).mean((2, 3)))

        def train(self, mode=True):
            super().train(mode)
            self.features[:FROZEN].eval()
            return self

    def augment(image):
        image = reshape(image)
        if random.random() < 0.5:
            image = image.transpose(Image.FLIP_LEFT_RIGHT)
        image = image.rotate(random.uniform(-12, 12), Image.BILINEAR)
        a = np.asarray(image.resize((SIZE, SIZE), Image.BILINEAR), np.float32) / 255
        if random.random() < 0.1:
            a = 1 - a  # some films are exported with white and black exchanged
        a = np.clip(np.clip(a, 0, 1) ** random.uniform(0.6, 1.6) * random.uniform(0.8, 1.2), 0, 1)
        return ((a - 0.449) / 0.226).astype(np.float32)[None]

    def judge(run, items):
        return np.array([int(np.argmax(run(tensor(image)[None]))) for image, _, _ in items])

    def table(said, items):
        """By source: how many, and how many were taken for each kind."""
        return {source: [int(sum(k == j for k, (_, _, s) in zip(said, items) if s == source)) for j in range(len(KINDS))] for source in counts["test"]}

    model = Kind()
    films, steps = parts["train"], len(parts["train"]) // BATCH
    optimiser = torch.optim.AdamW([*model.features[FROZEN:].parameters(), *model.head.parameters()], lr=3e-4, weight_decay=1e-4)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimiser, 3e-4, total_steps=EPOCHS * steps)
    share = np.bincount([k for _, k, _ in films], minlength=len(KINDS))
    loss_of = nn.CrossEntropyLoss(weight=torch.tensor(share.sum() / (len(KINDS) * share), dtype=torch.float32))
    history = []
    for epoch in range(EPOCHS):
        model.train()
        order, started, total = np.random.permutation(len(films)), time.time(), 0.0
        for step in range(steps):
            batch = [films[i] for i in order[step * BATCH : (step + 1) * BATCH]]
            loss = loss_of(model(torch.from_numpy(np.stack([augment(image) for image, _, _ in batch]))), torch.tensor([k for _, k, _ in batch]))
            optimiser.zero_grad(set_to_none=True)
            loss.backward()
            optimiser.step()
            schedule.step()
            total += loss.item()
        model.eval()
        with torch.inference_mode():
            said = judge(lambda x: model(torch.from_numpy(x)).numpy()[0], parts["val"])
        history.append({"epoch": epoch, "loss": round(total / steps, 4), "val": table(said, parts["val"]), "s": round(time.time() - started)})
        print(json.dumps(history[-1]), flush=True)

    torch.onnx.export(model.eval(), torch.zeros(1, 1, SIZE, SIZE), str(model_file), opset_version=17, input_names=["input"], output_names=["output"], dynamo=False)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        onnx.save(float16.convert_float_to_float16(onnx.load(str(model_file)), keep_io_types=True), str(model_file))
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    session = ort.InferenceSession(str(model_file), options, providers=["CPUExecutionProvider"])
    run = lambda x: session.run(None, {"input": x})[0][0]
    # the same films in another shape: a refusal here would mean the padding was learned, not the film
    random.seed(1)
    tall = [(pad(content(image).crop((26, 0, 230, 256)).resize((204, 256))), k, s) for image, k, s in parts["test"] if s == "nih"]
    result = {"id": "film-kind", "kinds": KINDS, "bytes": model_file.stat().st_size, "sha256": hashlib.sha256(model_file.read_bytes()).hexdigest(),
              "counts": counts, "history": history, "test_by_source": table(judge(run, parts["test"]), parts["test"]),
              "test_nih_cut_tall": table(judge(run, tall), tall)["nih"]}
    record.write_text(json.dumps(result, indent=1))
    print(json.dumps({k: v for k, v in result.items() if k != "history"}), flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
