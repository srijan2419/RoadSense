"""Build YOLO scenes from official road photos. Sign-specific augmentation is training-only."""

import cv2, numpy as np, pyarrow.parquet as pq
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json, random, csv, io, zipfile, hashlib
from collections import Counter, defaultdict
from fetch_signs import ROOT
from map_signs import ids

SITE = ROOT / "scenes"
CLASSES = ["STOP", "YIELD", "SPEED LIMIT", "NO ENTRY", "PEDESTRIAN CROSSING", "VEHICLE"]
cv2.setNumThreads(1)


def label(name):
    for i, k in enumerate(
        [
            "regulatory--stop--",
            "regulatory--yield--",
            "regulatory--maximum-speed-limit-",
            "regulatory--no-entry--",
            "--pedestrians-crossing--",
        ]
    ):
        if k in name:
            return i
    return -1


def decode(data, reduced=1):
    return cv2.imdecode(
        np.frombuffer(data, np.uint8), {1: 1, 2: 17, 4: 33}[reduced] | cv2.IMREAD_IGNORE_ORIENTATION
    )


def store_image(im, boxes, stem, split):
    h, w = im.shape[:2]
    lines = []
    for c, x, y, a, b in boxes:
        x, a = np.clip([x, a], 0, w)
        y, b = np.clip([y, b], 0, h)
        if a - x < 3 or b - y < 3:
            continue
        lines.append(
            f"{c} {(x + a) / 2 / w:.7f} {(y + b) / 2 / h:.7f} {(a - x) / w:.7f} {(b - y) / h:.7f}"
        )
    assert cv2.imwrite(
        str(SITE / "images" / split / (stem + ".jpg")), im, [cv2.IMWRITE_JPEG_QUALITY, 94]
    )
    (SITE / "labels" / split / (stem + ".txt")).write_text("\n".join(lines))
    return [int(line.split()[0]) for line in lines]


def scene(task):
    split, row, boxes, key = task
    rng = random.Random(key)
    w, h = row["width"], row["height"]
    if not boxes and rng.random() > (0.15 if split == "train" else 0.32):
        return
    if split == "train":
        if boxes:
            _, x, y, x1, y1 = rng.choice(boxes)
            side = round(min(min(w, h), max(192, max(y1 - y, x1 - x) * rng.uniform(3, 16))))
            ox = int(np.clip((x + x1) / 2 - side * rng.uniform(0.2, 0.8), 0, w - side))
            oy = int(np.clip((y + y1) / 2 - side * rng.uniform(0.2, 0.8), 0, h - side))
        else:
            side = min(w, h)
            ox = (w - side) // 2
            oy = (h - side) // 2
        factor = 4 if side > 2000 else 2 if side > 1000 else 1
        im = decode(row["image"]["bytes"], factor)
        ox = (ox // factor) * factor
        oy = (oy // factor) * factor
        side = (side // factor) * factor
        im = im[oy // factor : (oy + side) // factor, ox // factor : (ox + side) // factor]
        im = cv2.resize(
            im, (448, 448), interpolation=cv2.INTER_AREA if im.shape[0] > 448 else cv2.INTER_LINEAR
        )
        lab = []
        for c, x, y, a, b in boxes:
            inside = max(0, min(a, ox + side) - max(x, ox)) * max(0, min(b, oy + side) - max(y, oy))
            if inside / max(1, (a - x) * (b - y)) >= 0.55:
                lab.append(
                    [
                        c,
                        (x - ox) * 448 / side,
                        (y - oy) * 448 / side,
                        (a - ox) * 448 / side,
                        (b - oy) * 448 / side,
                    ]
                )
    else:
        factor = 2 if max(w, h) > 2800 else 1
        im = decode(row["image"]["bytes"], factor)
        scale = min(1, 1440 / max(w, h))
        im = cv2.resize(im, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)
        lab = [[c, x * scale, y * scale, a * scale, b * scale] for c, x, y, a, b in boxes]
    kept = store_image(im, lab, key, split)
    return dict(
        key=key,
        split=split,
        classes=kept,
        source=row["image"]["path"],
        sha256=hashlib.sha256(row["image"]["bytes"]).hexdigest(),
    )


def crops():
    db = defaultdict(list)
    lisa = ROOT / "lisa.zip"
    if not lisa.exists():
        import requests

        r = requests.get(
            "https://www.kaggle.com/api/v1/datasets/download/mmontiel/lisac-traffic-sign-classification-dataset",
            timeout=60,
        )
        r.raise_for_status()
        lisa.write_bytes(r.content)
    with zipfile.ZipFile(lisa) as z:
        for r in csv.DictReader(io.StringIO(z.read("lisaC/gt_train.csv").decode()), delimiter=";"):
            n = r["class_name"]
            k = (
                0
                if n == "stop"
                else 4
                if n == "pedestrianCrossing"
                else 2
                if n.startswith("speedLimit")
                else -1
            )
            if k >= 0:
                db[k].append(decode(z.read("lisaC/" + r["filename"])))
    for batch in pq.ParquetFile(ROOT / "gt_train.parquet").iter_batches(512):
        for row in batch.to_pylist():
            c = row["ClassId"]
            k = {14: 0, 13: 1, 17: 3, 27: 4}.get(c, 2 if c in (0, 1, 2, 3, 4, 5, 7, 8) else -1)
            if k < 0 or row["Width"] < 38:
                continue
            img = decode(row["Path"]["bytes"])
            img = img[row["Roi.Y1"] : row["Roi.Y2"] + 1, row["Roi.X1"] : row["Roi.X2"] + 1]
            if k == 2 and len(db[k]) >= 850:
                continue
            db[k].append(img)
    return db


def training_backgrounds(records):
    rng = random.Random(42)
    db = crops()
    items = json.loads((ROOT.parent / "run01" / "split.json").read_text())["train"]
    with zipfile.ZipFile(ROOT.parent / "bdd100k_seg_2018.zip") as z:
        for j, (ii, mm, _) in enumerate(items[:750]):
            im = decode(z.read(ii))
            mask = cv2.imdecode(np.frombuffer(z.read(mm), np.uint8), 0)
            h, w = im.shape[:2]
            if mask.shape != (h, w):
                continue
            offset = rng.randint(0, w - h)
            im = cv2.resize(im[:, offset : offset + h], (448, 448), interpolation=cv2.INTER_AREA)
            mask = cv2.resize(mask[:, offset : offset + h], (448, 448), interpolation=cv2.INTER_NEAREST)
            lab = []
            for cid in (13, 14, 15):
                for x, y, bh, bv, area in cv2.connectedComponentsWithStats(
                    (mask == cid).astype(np.uint8)
                )[2][1:]:
                    if area >= 110 and area > 0.27 * bh * bv and 0.45 < bh / bv < 4:
                        lab.append([5, x, y, x + bh, y + bv])
            if j < 550:
                for slot in range(2):
                    c = (j * 2 + slot) % 5
                    patch = rng.choice(db[c])
                    size = rng.randint(25, 107)
                    ww = min(126, max(16, round(patch.shape[1] * size / patch.shape[0])))
                    x = rng.randint(5, 210 - ww) + slot * 223
                    y = rng.randint(6, 224 - size)
                    patch = cv2.resize(patch, (ww, size))
                    im[y : y + size, x : x + ww] = patch
                    lab.append([c, x, y, x + ww, y + size])
            key = f"bdd_{j:04}"
            records.append(
                dict(
                    key=key,
                    split="train",
                    source=ii,
                    classes=store_image(im, lab, key, "train"),
                    pasted=j < 550,
                )
            )


def main():
    mapping = json.loads((ROOT / "mapping.json").read_text())
    print("Verified IDs", len(mapping), flush=True)
    records = []
    seen = set()
    for kind in ("images", "labels"):
        for split in ("train", "val", "test"):
            (SITE / kind / split).mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(5) as pool:
        sources = [ROOT / "mt_val01.parquet", ROOT / "mt_val00.parquet"] + [
            ROOT / f"mt_train{i:02d}.parquet" for i in range(9)
        ]
        for path in sources:
            split = "test" if "val01" in path.name else "val" if "val00" in path.name else "train"
            f = pq.ParquetFile(path)
            names = ids(f)
            for batch in f.iter_batches(35):
                tasks = []
                for r in batch.to_pylist():
                    key = Path(r["image"]["path"]).stem
                    if key in seen:
                        continue
                    seen.add(key)
                    boxes = []
                    for c, box in zip(r["objects"]["category"], r["objects"]["bbox"]):
                        i = label(mapping.get(str(names[c]), {}).get("label", ""))
                        if i >= 0:
                            boxes.append([i, *box])
                    tasks.append((split, r, boxes, "mt_" + key))
                records.extend(x for x in pool.map(scene, tasks) if x)
            print(path.name, len(records), flush=True)
    shas = [r["sha256"] for r in records]
    assert len(shas) == len(set(shas)), "Duplicate source photo"
    training_backgrounds(records)
    (SITE / "records.json").write_text(json.dumps(records, indent=1))
    (SITE / "roads.yaml").write_text(
        "path: "
        + SITE.as_posix()
        + "\ntrain: images/train\nval: images/val\ntest: images/test\nnames: "
        + json.dumps(CLASSES)
        + "\n"
    )
    for s in ("train", "val", "test"):
        print(s, Counter(c for r in records if r["split"] == s for c in r["classes"]))


if __name__ == "__main__":
    main()
