"""P6 bone fracture, v2: DenseNet121 on FracAtlas (CC BY 4.0) with 14x14 maps that training holds on the boxed fracture
(v1 classified well but its map peak was inside a box on 9 of 103 validation films).

The test split is made and counted, never scored. COUNT_ONLY=1 counts and stops (no torch needed).
On Kaggle: GPU and internet on. Elsewhere: FRAC_ZIP=<FracAtlas.zip> OUT_DIR=<folder>.
"""
import csv, hashlib, io, json, os, random, re, time, urllib.request, zipfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageFile

URL = "https://ndownloader.figshare.com/files/65518038"
MD5 = "fe9da2c7c285915ebee69dfdab8fd396"
SEED, SIZE, EPOCHS, BATCH = 0, 224, 20, 32
GRID = 14
# how much "look at the fracture" counts beside "name it right"
LOCATE = 0.3
# only to see that the code runs, on a processor
SMOKE = os.environ.get("SMOKE") == "1"
OUT = Path(os.environ.get("OUT_DIR", "/kaggle/working"))
ImageFile.LOAD_TRUNCATED_IMAGES = True


def on_kaggle() -> Path:
    """figshare answers 403 to Kaggle's machines, so there the published zip is attached as a dataset, renamed to
    FracAtlas.bin so that Kaggle does not unpack it."""
    for root, _, files in os.walk("/kaggle/input", followlinks=True):
        if "FracAtlas.bin" in files:
            return Path(root) / "FracAtlas.bin"
    raise RuntimeError("attach a dataset that holds FracAtlas.zip under the name FracAtlas.bin")


def archive() -> zipfile.ZipFile:
    local = os.environ.get("FRAC_ZIP")
    if local:
        path = Path(local)
    elif Path("/kaggle").is_dir():
        path = on_kaggle()
    else:
        path = Path("/tmp/FracAtlas.zip")
        if not path.exists():
            with urllib.request.urlopen(urllib.request.Request(URL, headers={"User-Agent": "Mozilla/5.0"})) as response:
                path.write_bytes(response.read())
    print("data:", path, flush=True)
    digest = hashlib.md5(path.read_bytes()).hexdigest()
    if digest != MD5:
        raise RuntimeError(f"the download does not match the published hash: {digest}")
    return zipfile.ZipFile(path)


def load():
    """[(name, label, grey 256x256 padded to a square)], plus what was wrong with the files."""
    z = archive()
    names = z.namelist()
    files = {}
    for n in names:
        if n.startswith("FracAtlas/images/") and n.lower().endswith(".jpg"):
            files.setdefault(n.rsplit("/", 1)[1], []).append(n)
    table = list(csv.DictReader(io.StringIO(z.read("FracAtlas/dataset.csv").decode())))
    items, truncated, unreadable, wrong_folder = [], [], [], []
    for row in table:
        name, label = row["image_id"], int(row["fractured"])
        data = z.read(files[name][0])
        if ("/Fractured/" in files[name][0]) != bool(label):
            wrong_folder.append(name)
        if not data.endswith(b"\xff\xd9"):
            truncated.append(name)
        try:
            image = Image.open(io.BytesIO(data)).convert("L")
        except Exception:
            unreadable.append(name)
            continue
        side = max(image.size)
        square = Image.new("L", (side, side), 0)
        square.paste(image, ((side - image.width) // 2, (side - image.height) // 2))
        items.append((name, label, square.resize((256, 256), Image.BILINEAR)))
    notes = {"rows": len(table), "files": sum(len(v) for v in files.values()), "in_two_folders": sum(len(v) > 1 for v in files.values()),
             "truncated": len(truncated), "unreadable": unreadable, "label_differs_from_folder": wrong_folder}
    return items, notes


def boxes(z: zipfile.ZipFile, name: str) -> Image.Image:
    """The fracture boxes of one film, padded and scaled as the film is."""
    x = z.read(f"FracAtlas/Annotations/PASCAL VOC/{name[:-4]}.xml").decode()
    get = lambda text, key: int(float(re.search(f"<{key}>([^<]+)<", text).group(1)))
    w, h = get(x, "width"), get(x, "height")
    side = max(w, h)
    mask = np.zeros((256, 256), np.uint8)
    for box in re.findall("<bndbox>(.*?)</bndbox>", x, re.S):
        x0, x1 = ((get(box, k) + (side - w) // 2) * 256 / side for k in ("xmin", "xmax"))
        y0, y1 = ((get(box, k) + (side - h) // 2) * 256 / side for k in ("ymin", "ymax"))
        mask[int(y0) : int(np.ceil(y1)), int(x0) : int(np.ceil(x1))] = 255
    return Image.fromarray(mask)


def clusters(items, near: float = 0.97) -> np.ndarray:
    """There is no patient id: images whose 64x64 thumbnails correlate by `near` or more count as one patient.
    (A difference hash, as the plan had it, chains dark films together: 1,955 images became one patient.)"""
    a = np.array([np.asarray(im.resize((64, 64), Image.BILINEAR), np.float32).ravel() for _, _, im in items])
    a -= a.mean(1, keepdims=True)
    a /= np.linalg.norm(a, axis=1, keepdims=True) + 1e-9
    close = np.triu(a @ a.T >= near, 1)
    parent = list(range(len(items)))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i, j in zip(*np.nonzero(close)):
        parent[root(int(j))] = root(int(i))
    return np.array([root(i) for i in range(len(items))])


def split(items):
    """70/15/15 by cluster."""
    groups = clusters(items)
    order = sorted(set(groups.tolist()))
    random.Random(SEED).shuffle(order)
    a, b = round(len(order) * 0.70), round(len(order) * 0.85)
    part = {g: "train" if i < a else "val" if i < b else "test" for i, g in enumerate(order)}
    parts = {name: [it for it, g in zip(items, groups) if part[g] == name] for name in ("train", "val", "test")}
    sizes = np.bincount(np.unique(groups, return_inverse=True)[1])
    return parts, {"clusters": len(order), "images_in_a_cluster": int(sizes[sizes > 1].sum()), "largest_cluster": int(sizes.max())}


def auroc(y, p):
    order = np.argsort(p, kind="stable")
    rank = np.empty(len(p))
    rank[order] = np.arange(1, len(p) + 1)
    for value in np.unique(p):
        rank[p == value] = rank[p == value].mean()
    pos = y.sum()
    return float((rank[y == 1].sum() - pos * (pos + 1) / 2) / (pos * (len(y) - pos)))


def train(parts, masks, device):
    import torch
    import torchvision
    from torch import nn
    from torch.utils.data import DataLoader, Dataset

    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    blank = Image.new("L", (256, 256), 0)

    class Films(Dataset):
        def __init__(self, items, augment=False):
            self.items, self.augment = items, augment

        def __len__(self):
            return len(self.items)

        def __getitem__(self, i):
            name, label, image = self.items[i]
            mask = masks.get(name, blank)
            if self.augment:
                angle = random.uniform(-15, 15)
                image, mask = image.rotate(angle, Image.BILINEAR), mask.rotate(angle, Image.NEAREST)
                if random.random() < 0.5:
                    image, mask = image.transpose(Image.FLIP_LEFT_RIGHT), mask.transpose(Image.FLIP_LEFT_RIGHT)
                crop = int(256 * random.uniform(0.85, 1.0))
                x, y = random.randint(0, 256 - crop), random.randint(0, 256 - crop)
                image, mask = image.crop((x, y, x + crop, y + crop)), mask.crop((x, y, x + crop, y + crop))
            a = np.asarray(image.resize((SIZE, SIZE), Image.BILINEAR), dtype=np.float32) / 255
            if self.augment:
                a = np.clip(a * random.uniform(0.85, 1.15) + random.uniform(-0.05, 0.05), 0, 1)
            m = np.asarray(mask.resize((SIZE, SIZE), Image.NEAREST)) > 127
            return torch.from_numpy((a - 0.449) / 0.226)[None], float(label), torch.from_numpy(m.astype(np.float32))[None]

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            weights = None if SMOKE else torchvision.models.DenseNet121_Weights.IMAGENET1K_V1
            net = torchvision.models.densenet121(weights=weights)
            self.features = net.features
            # 14x14 instead of 7x7: the last pooling goes, and the last block looks two apart to see as far as before
            self.features.transition3.pool = nn.Identity()
            for layer in self.features.denseblock4.modules():
                if isinstance(layer, nn.Conv2d) and layer.kernel_size == (3, 3):
                    layer.dilation, layer.padding = (2, 2), (2, 2)
            self.classifier = nn.Linear(net.classifier.in_features, 1)

        def forward(self, x):
            f = torch.relu(self.features(x.repeat(1, 3, 1, 1)))
            return self.classifier(f.mean((2, 3))), f

    def maps_of(model, f):
        return torch.einsum("bchw,kc->bkhw", f, model.classifier.weight)

    class Exported(nn.Module):
        """[1, K + 196 K]: logits then maps, K = 1."""

        def __init__(self, model):
            super().__init__()
            self.model = model

        def forward(self, x):
            logits, f = self.model(x)
            return torch.cat([logits, maps_of(self.model, f).flatten(1)], 1)

    def locate(maps, m):
        """How much of the map (softmax over its cells) lies on the boxed fracture; films without a box do not count."""
        has = m.flatten(1).sum(1) > 0
        if not has.any():
            return maps.sum() * 0
        own = maps[has, 0].flatten(1).float()
        cells = nn.functional.adaptive_max_pool2d(m[has], GRID).flatten(1)
        return -torch.logsumexp(own.log_softmax(1).masked_fill(cells == 0, float("-inf")), 1).mean()

    @torch.inference_mode()
    def judge(model, loader):
        """Scores, and how often the map's peak is inside a box."""
        model.eval()
        probs, hit, of = [], 0, 0
        for x, _, m in loader:
            logits, f = model(x.to(device))
            probs.append(logits[:, 0].float().sigmoid().cpu())
            big = nn.functional.interpolate(maps_of(model, f).float(), (SIZE, SIZE), mode="bicubic", align_corners=False).cpu()
            for i in range(len(x)):
                if m[i].sum() > 0:
                    y, x_ = divmod(int(big[i, 0].argmax()), SIZE)
                    hit += int(m[i, 0, y, x_] > 0)
                    of += 1
        return torch.cat(probs).numpy(), hit / max(1, of)

    model = Net().to(device)
    if SMOKE:
        parts = {name: part[::40] for name, part in parts.items()}
    loader = DataLoader(Films(parts["train"], True), 4 if SMOKE else BATCH, shuffle=True, num_workers=0 if SMOKE else 2, drop_last=True)
    val = DataLoader(Films(parts["val"]), 4 if SMOKE else BATCH)
    labels = np.array([l for _, l, _ in parts["val"]])
    epochs = 1 if SMOKE else EPOCHS
    optimiser = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimiser, epochs * len(loader))
    scaler = torch.amp.GradScaler(enabled=device.type == "cuda")
    loss_of = nn.BCEWithLogitsLoss()
    best, history, started = -1.0, [], time.time()
    for epoch in range(epochs):
        model.train()
        total = 0.0
        for x, y, m in loader:
            optimiser.zero_grad(set_to_none=True)
            with torch.autocast(device.type, enabled=device.type == "cuda"):
                logits, f = model(x.to(device))
                loss = loss_of(logits[:, 0], y.float().to(device)) + LOCATE * locate(maps_of(model, f), m.to(device))
            scaler.scale(loss).backward()
            scaler.step(optimiser)
            scaler.update()
            schedule.step()
            total += loss.item()
        p, hit = judge(model, val)
        area = auroc(labels, p)
        history.append({"epoch": epoch, "loss": round(total / len(loader), 4), "val_auroc": round(area, 4), "val_peak_in_box": round(hit, 4)})
        print(history[-1], flush=True)
        # both matter: the answer, and where it looked
        if (area + hit) / 2 > best:
            best, kept, chosen = (area + hit) / 2, p, history[-1]
            torch.save(model.state_dict(), OUT / "densenet121-v2.pt")
    seconds = round(time.time() - started)
    # the highest cut that still finds 90% of the fractures (the owner's choice)
    positives = np.sort(kept[labels == 1])
    cut = float(positives[int(np.floor(0.10 * len(positives)))])
    model.load_state_dict(torch.load(OUT / "densenet121-v2.pt", map_location=device, weights_only=True))
    exported = Exported(model).cpu().eval()
    onnx_path = OUT / "densenet121-v2.onnx"
    torch.onnx.export(exported, torch.zeros(1, 1, SIZE, SIZE), str(onnx_path), opset_version=17,
                      input_names=["input"], output_names=["output"], dynamo=False)
    # the fractured validation film nearest the cut, and what PyTorch says, for the browser check
    index = int(np.argmin(np.where(labels == 1, np.abs(kept - cut), np.inf)))
    x = Films(parts["val"])[index][0][None]
    with torch.inference_mode():
        np.savez(OUT / "densenet121-v2-sample.npz", input=x.numpy(), output=exported(x).numpy(), name=parts["val"][index][0])
    return {"chosen": chosen, "threshold": round(cut, 5),
            "val_sensitivity": round(float((kept[labels == 1] >= cut).mean()), 4),
            "val_specificity": round(float((kept[labels == 0] < cut).mean()), 4),
            "seconds": seconds, "onnx_fp32_bytes": onnx_path.stat().st_size, "history": history}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    items, notes = load()
    parts, grouping = split(items)
    counts = {name: {"images": len(p), "fractured": sum(l for _, l, _ in p)} for name, p in parts.items()}
    result = {"data": "FracAtlas", "files": notes, "grouping": grouping, "counts": counts, "seed": SEED}
    print(json.dumps(result, indent=1), flush=True)
    (OUT / "counts.json").write_text(json.dumps(result, indent=1))
    if os.environ.get("COUNT_ONLY") == "1":
        return
    import torch

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda" and not SMOKE:
        raise RuntimeError("no GPU: turn it on in the notebook settings")
    z = archive()
    masks = {name: boxes(z, name) for part in parts.values() for name, label, _ in part if label}
    result["fractured_with_a_box"] = sum(bool(np.asarray(m).any()) for m in masks.values())
    print("fractured films with a box:", result["fractured_with_a_box"], "of", len(masks), flush=True)
    result["densenet121_v2"] = train(parts, masks, device)
    (OUT / "metrics-v2.json").write_text(json.dumps(result, indent=1))
    print("done", json.dumps({k: v for k, v in result["densenet121_v2"].items() if k != "history"}), flush=True)


if __name__ == "__main__":
    main()
