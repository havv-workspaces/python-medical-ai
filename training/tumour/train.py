"""Brain tumour type on one T1 slice (BRISC 2025, CC BY 4.0): DenseNet121, four classes, a 14x14 map per class that training
holds on the tumour mask (v2: v1 classified well but its maps were not on the tumour).

Runs on Kaggle (GPU and internet on). On another machine: BRISC_DIR=<unzipped data> OUT_DIR=<folder> SMOKE=1.
Writes model.pt, tumour-v2.onnx (logits then four 14x14 maps), metrics.json.
"""
import csv, hashlib, io, json, os, random, time, urllib.request, zipfile
from pathlib import Path

import numpy as np
import torch
import torchvision
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset

URL = "https://zenodo.org/api/records/17524350/files/brisc2025.zip/content"
MD5 = "800d8c2699c1538b2cf9c3e787a49852"
CLASSES = ["glioma", "meningioma", "pituitary", "no_tumor"]
SEED, SIZE, EPOCHS, BATCH = 0, 224, 20, 32
GRID = 14
# how much "look at the tumour" counts beside "name it right"
LOCATE = 0.3
SMOKE = os.environ.get("SMOKE") == "1"
if SMOKE:
    BATCH = 4  # only to see that the code runs, under a small memory cap
OUT = Path(os.environ.get("OUT_DIR", "/kaggle/working"))


def data_dir() -> Path:
    if local := os.environ.get("BRISC_DIR"):
        return Path(local)
    zipped = Path("/tmp/brisc2025.zip")
    urllib.request.urlretrieve(URL, zipped)
    digest = hashlib.md5(zipped.read_bytes()).hexdigest()
    if digest != MD5:
        raise RuntimeError(f"the download does not match the published hash: {digest}")
    with zipfile.ZipFile(zipped) as archive:
        archive.extractall("/tmp/brisc")
    return Path("/tmp/brisc")


def find(root: Path, name: str) -> Path:
    return next(root.rglob(name))


def rows(root: Path):
    """(path, class, split) of the classification task, from the files themselves."""
    base = next(p for p in root.rglob("classification_task") if p.is_dir())
    out = []
    for path in sorted(base.rglob("*.jpg")):
        split = "test" if "_test_" in path.name else "train"
        out.append((path, CLASSES.index(path.parent.name), split))
    return out


def dhash(path: Path) -> int:
    small = np.asarray(Image.open(path).convert("L").resize((9, 8), Image.BILINEAR), dtype=np.int16)
    return int("".join("1" if b else "0" for b in (small[:, 1:] > small[:, :-1]).ravel()), 2)


def clusters(hashes: np.ndarray, near: int = 4) -> np.ndarray:
    """Images whose hashes differ in `near` bits or fewer are one cluster (there is no patient id to split by)."""
    parent = list(range(len(hashes)))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    bits = np.unpackbits(hashes.astype(">u8").view(np.uint8).reshape(-1, 8), axis=1).astype(np.int16)
    ones = bits.sum(1)
    for i in range(len(hashes)):
        distance = ones[i] + ones[i + 1 :] - 2 * (bits[i + 1 :] @ bits[i])
        for j in np.nonzero(distance <= near)[0]:
            parent[root(i + 1 + int(j))] = root(i)
    return np.array([root(i) for i in range(len(hashes))])


def split(items):
    """The published test set stays. Train images near a test image are dropped; the rest is split 85/15 by cluster."""
    hashes = np.array([dhash(p) for p, _, _ in items], dtype=np.uint64)
    groups = clusters(hashes)
    test_groups = {g for g, (_, _, s) in zip(groups, items) if s == "test"}
    test = [it for it in items if it[2] == "test"]
    kept = [(g, it) for g, it in zip(groups, items) if it[2] == "train" and g not in test_groups]
    order = sorted({g for g, _ in kept})
    random.Random(SEED).shuffle(order)
    held = set(order[: int(len(order) * 0.15)])
    train = [it for g, it in kept if g not in held]
    val = [it for g, it in kept if g in held]
    dropped = sum(s == "train" for _, _, s in items) - len(kept)
    return train, val, test, dropped


def square(image: Image.Image) -> Image.Image:
    side = max(image.size)
    out = Image.new("L", (side, side), 0)
    out.paste(image, ((side - image.width) // 2, (side - image.height) // 2))
    return out


def masks_of(root: Path) -> dict:
    """Tumour masks by file name (the classification and segmentation images of a name are the same bytes)."""
    return {p.stem: p for p in root.rglob("*.png") if "masks" in p.parts}


class Slices(Dataset):
    """Padded to a square, never cropped; one grey channel. The mask (all 0 where there is none) moves with the image."""

    def __init__(self, items, masks, augment=False):
        self.items, self.masks, self.augment = items, masks, augment

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        path, label, _ = self.items[i]
        image = square(Image.open(path).convert("L"))
        mask = square(Image.open(self.masks[path.stem]).convert("L")) if path.stem in self.masks else Image.new("L", image.size, 0)
        if self.augment:
            angle = random.uniform(-15, 15)
            image, mask = image.rotate(angle, Image.BILINEAR), mask.rotate(angle, Image.NEAREST)
            if random.random() < 0.5:
                image, mask = image.transpose(Image.FLIP_LEFT_RIGHT), mask.transpose(Image.FLIP_LEFT_RIGHT)
            side = image.width
            crop = int(side * random.uniform(0.85, 1.0))
            x, y = random.randint(0, side - crop), random.randint(0, side - crop)
            image, mask = image.crop((x, y, x + crop, y + crop)), mask.crop((x, y, x + crop, y + crop))
        a = np.asarray(image.resize((SIZE, SIZE), Image.BILINEAR), dtype=np.float32) / 255
        if self.augment:
            a = np.clip(a * random.uniform(0.85, 1.15) + random.uniform(-0.05, 0.05), 0, 1)
        m = np.asarray(mask.resize((SIZE, SIZE), Image.NEAREST)) > 127
        return torch.from_numpy((a - 0.449) / 0.226)[None], label, torch.from_numpy(m.astype(np.float32))[None]


class Tumour(nn.Module):
    """Takes one grey channel. `maps` is the class activation map of each class on the 7x7 grid."""

    def __init__(self, pretrained=True):
        super().__init__()
        weights = torchvision.models.DenseNet121_Weights.IMAGENET1K_V1 if pretrained else None
        net = torchvision.models.densenet121(weights=weights)
        self.features = net.features
        # 14x14 instead of 7x7: the last pooling goes, and the last block looks two apart to see as far as before
        self.features.transition3.pool = nn.Identity()
        for layer in self.features.denseblock4.modules():
            if isinstance(layer, nn.Conv2d) and layer.kernel_size == (3, 3):
                layer.dilation, layer.padding = (2, 2), (2, 2)
        self.classifier = nn.Linear(net.classifier.in_features, len(CLASSES))

    def forward(self, x):
        features = torch.relu(self.features(x.repeat(1, 3, 1, 1)))
        return self.classifier(features.mean((2, 3))), features


def class_maps(model, features):
    return torch.einsum("bchw,kc->bkhw", features, model.classifier.weight)


def locate(maps, labels, masks):
    """How much of the true class's map (softmax over its cells) lies on the tumour; only images with a mask count."""
    has = masks.flatten(1).sum(1) > 0
    if not has.any():
        return maps.sum() * 0
    own = maps[has, labels[has]].flatten(1).float()
    cells = nn.functional.adaptive_max_pool2d(masks[has], GRID).flatten(1)
    log_inside = torch.logsumexp(own.log_softmax(1).masked_fill(cells == 0, float("-inf")), 1)
    return -log_inside.mean()


class Exported(nn.Module):
    """[1, K + 196 K]: logits then maps, the layout the chest model has, on a 14x14 grid."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x):
        logits, features = self.model(x)
        return torch.cat([logits, class_maps(self.model, features).flatten(1)], 1)


@torch.inference_mode()
def predict(model, loader, device):
    model.eval()
    probs, labels = [], []
    for x, y, _ in loader:
        with torch.autocast(device.type, enabled=device.type == "cuda"):
            logits, _ = model(x.to(device))
        probs.append(logits.float().softmax(1).cpu())
        labels.append(y)
    return torch.cat(probs).numpy(), torch.cat(labels).numpy()


def auroc(y, p):
    order = np.argsort(p, kind="stable")
    rank = np.empty(len(p))
    rank[order] = np.arange(1, len(p) + 1)
    for value in np.unique(p):
        rank[p == value] = rank[p == value].mean()
    pos = y.sum()
    return float((rank[y == 1].sum() - pos * (pos + 1) / 2) / (pos * (len(y) - pos)))


def report(probs, labels):
    pred = probs.argmax(1)
    matrix = [[int(((labels == t) & (pred == p)).sum()) for p in range(len(CLASSES))] for t in range(len(CLASSES))]
    recall = [matrix[i][i] / max(1, sum(matrix[i])) for i in range(len(CLASSES))]
    precision = [matrix[i][i] / max(1, sum(r[i] for r in matrix)) for i in range(len(CLASSES))]
    f1 = [2 * r * q / max(1e-9, r + q) for r, q in zip(recall, precision)]
    return {
        "n": len(labels), "accuracy": float((pred == labels).mean()), "macro_f1": float(np.mean(f1)),
        "recall": dict(zip(CLASSES, recall)), "precision": dict(zip(CLASSES, precision)),
        "auroc": {c: auroc((labels == i).astype(int), probs[:, i]) for i, c in enumerate(CLASSES) if 0 < (labels == i).sum() < len(labels)},
        "confusion_true_by_predicted": matrix,
    }


@torch.inference_mode()
def pointing(model, items, masks, device):
    """Explainability on tumour images with a mask: the peak of the true class's map on the mask, and how much of the
    map's positive weight sits on the tumour's cells."""
    model.eval()
    out = {c: {"on_the_tumour": 0, "of": 0, "weight_on_tumour_cells": 0.0} for c in CLASSES[:3]}
    loader = DataLoader(Slices([it for it in items if it[0].stem in masks], masks), BATCH)
    for x, labels, mask in loader:
        _, features = model(x.to(device))
        maps = class_maps(model, features).float().cpu()
        for i, label in enumerate(labels.tolist()):
            cam = maps[i, label].clamp(min=0)
            big = nn.functional.interpolate(cam[None, None], (SIZE, SIZE), mode="bicubic", align_corners=False)[0, 0]
            y, x_ = divmod(int(big.argmax()), SIZE)
            cells = nn.functional.adaptive_max_pool2d(mask[i : i + 1], GRID)[0, 0]
            s = out[CLASSES[label]]
            s["on_the_tumour"] += int(mask[i, 0, y, x_] > 0)
            s["of"] += 1
            s["weight_on_tumour_cells"] += float((cam * cells).sum() / cam.sum().clamp(min=1e-9))
    for s in out.values():
        s["weight_on_tumour_cells"] = round(s["weight_on_tumour_cells"] / max(1, s["of"]), 4)
    return out


def hit_rate(p):
    return float(np.mean([s["on_the_tumour"] / max(1, s["of"]) for s in p.values()]))


def main():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    OUT.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    root = data_dir()
    items = rows(root)
    train, val, test, dropped = split(items)
    counts = {name: [sum(c == i for _, c, _ in part) for i in range(len(CLASSES))] for name, part in (("train", train), ("val", val), ("test", test))}
    print("counts", counts, "train images dropped as near a test image", dropped, flush=True)
    if SMOKE:
        train, val, test = train[::40], val[::10], test[::10]
    workers = 0 if SMOKE or os.name == "nt" else 2
    masks = masks_of(root)
    print("tumour images with a mask", {name: f"{sum(p.stem in masks for p, c, _ in part if c < 3)}/{sum(c < 3 for _, c, _ in part)}" for name, part in (("train", train), ("val", val), ("test", test))}, flush=True)
    loader = DataLoader(Slices(train, masks, augment=True), BATCH, shuffle=True, num_workers=workers, drop_last=True)
    plain = lambda part: DataLoader(Slices(part, masks), BATCH, num_workers=workers)
    model = Tumour(pretrained=True).to(device)
    epochs = 1 if SMOKE else EPOCHS
    optimiser = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimiser, epochs * len(loader))
    scaler = torch.amp.GradScaler(enabled=device.type == "cuda")
    loss_of = nn.CrossEntropyLoss()
    best, history = -1.0, []
    for epoch in range(epochs):
        model.train()
        started, total = time.time(), 0.0
        for x, y, mask in loader:
            optimiser.zero_grad(set_to_none=True)
            y = y.to(device)
            with torch.autocast(device.type, enabled=device.type == "cuda"):
                logits, features = model(x.to(device))
                loss = loss_of(logits, y) + LOCATE * locate(class_maps(model, features), y, mask.to(device))
            scaler.scale(loss).backward()
            scaler.step(optimiser)
            scaler.update()
            schedule.step()
            total += loss.item()
        f1 = report(*predict(model, plain(val), device))["macro_f1"]
        hit = hit_rate(pointing(model, val, masks, device))
        # both matter: the name, and where it looked
        score = (f1 + hit) / 2
        history.append({"epoch": epoch, "loss": total / len(loader), "val_macro_f1": round(f1, 4), "val_pointing": round(hit, 4), "s": round(time.time() - started)})
        print(history[-1], flush=True)
        if score > best:
            best = score
            torch.save(model.state_dict(), OUT / "model.pt")
    model.load_state_dict(torch.load(OUT / "model.pt", map_location=device, weights_only=True))
    # v2's design was chosen after seeing v1 on this test set: these numbers are a little kind
    tested = report(*predict(model, plain(test), device))
    missed = sum(row[3] for row in tested["confusion_true_by_predicted"][:3])
    metrics = {"version": 2, "data": "BRISC 2025", "counts": counts, "dropped_near_test": dropped, "seed": SEED, "locate": LOCATE, "best_val_score": best,
               "history": history, "test": tested, "tumours_called_no_tumor": missed, "pointing": pointing(model, test, masks, device), "smoke": SMOKE}
    onnx_path = OUT / "tumour-v2.onnx"
    torch.onnx.export(Exported(model).cpu().eval(), torch.zeros(1, 1, SIZE, SIZE), str(onnx_path), opset_version=17,
                      input_names=["input"], output_names=["output"], dynamo=False)
    metrics["onnx"] = {"bytes": onnx_path.stat().st_size, "sha256": hashlib.sha256(onnx_path.read_bytes()).hexdigest()}
    (OUT / "metrics.json").write_text(json.dumps(metrics, indent=1))
    print(json.dumps({"test": metrics["test"], "tumours_called_no_tumor": missed, "pointing": metrics["pointing"]}, indent=1))


if __name__ == "__main__":
    main()
