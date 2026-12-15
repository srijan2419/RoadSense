"""Write raw detection measurements. Uses the same label order, NMS and box convention as the app."""

from collections import Counter
from pathlib import Path
from PIL import Image
import argparse, json, csv, time
import numpy as np
from roadsigns import CLASSES, Native, letterbox, decode, iou, digest


def ap101(hits, total):
    if total == 0:
        return None
    tp = np.cumsum(hits, dtype=np.float64)
    prec = tp / (np.arange(len(hits)) + 1)
    rec = tp / total
    return float(np.mean([np.max(prec[rec >= r], initial=0) for r in np.linspace(0, 1, 101)]))


def score(records, dest, meta):
    dest.mkdir(exist_ok=True, parents=True)
    thresholds = np.arange(10) * 0.05 + 0.5
    confusion = np.zeros((6, 6), int)
    bysize = Counter()
    truth = Counter()
    preds = [[] for _ in range(5)]
    for item in records:
        gt = item["truth"]
        rows = item["predicted"]
        for c, _ in gt:
            truth[c] += 1
        outcomes = [[] for _ in rows]
        for m, t in enumerate(thresholds):
            used = set()
            for number, (c, b, conf) in enumerate(rows):
                overlap, j = max(
                    ((iou(b, box), j) for j, (k, box) in enumerate(gt) if k == c and j not in used),
                    default=(0, -1),
                )
                hit = overlap >= t
                if hit:
                    used.add(j)
                outcomes[number].append(hit)
        for (c, b, conf), hits in zip(rows, outcomes):
            preds[c].append((conf, hits))
        used = set()
        for c, b, conf in rows:
            if conf < 0.36:
                continue
            overlap, j = max(
                ((iou(b, box), j) for j, (k, box) in enumerate(gt) if j not in used), default=(0, -1)
            )
            if overlap < 0.5:
                confusion[5, c] += 1
            else:
                confusion[gt[j][0], c] += 1
                used.add(j)
        for j, (k, b) in enumerate(gt):
            if j not in used:
                confusion[k, 5] += 1
        used = set()
        for c, b, conf in rows:
            if conf < 0.36:
                continue
            overlap, j = max(
                ((iou(b, box), j) for j, (k, box) in enumerate(gt) if k == c and j not in used),
                default=(0, -1),
            )
            if overlap >= 0.5:
                used.add(j)
        for j, (k, (_, _, w, h)) in enumerate(gt):
            bucket = "small" if w * h < 32**2 else "medium" if w * h < 96**2 else "large"
            for subset in [bucket, item["light"]]:
                bysize[(k, subset, "gt")] += 1
                bysize[(k, subset, "hit")] += int(j in used)
    rows = []
    for c in range(5):
        events = sorted(preds[c], key=lambda t: -t[0])
        aps = [ap101([v[m] for _, v in events], truth[c]) for m in range(10)]
        tp = sum(int(hits[0]) for sc, hits in events if sc >= 0.36)
        n = sum(int(sc >= 0.36) for sc, _ in events)
        rows.append(
            [
                CLASSES[c],
                truth[c],
                n,
                tp,
                tp / max(n, 1),
                tp / max(truth[c], 1),
                aps[0],
                float(np.mean(aps)),
            ]
        )
    with (dest / "detection.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "class",
                "ground_truth",
                "predictions",
                "true_positive",
                "precision",
                "recall",
                "AP50",
                "AP50_95",
            ]
        )
        w.writerows(rows)
        w.writerow(["macro", "", "", "", *np.mean([r[4:] for r in rows], axis=0)])
    names = list(CLASSES[:5]) + ["BACKGROUND"]
    with (dest / "confusion.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["actual / predicted", *names])
        for name, row in zip(names, confusion):
            w.writerow([name, *row])
    with (dest / "subsets.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["class", "subset", "ground_truth", "true_positive"])
        for c in range(5):
            for cat in ("small", "medium", "large", "low_luminance", "other_luminance"):
                w.writerow([CLASSES[c], cat, bysize[c, cat, "gt"], bysize[c, cat, "hit"]])
    meta.update(
        images=len(records),
        confidence=0.36,
        match_iou=0.5,
        ap_iou=[0.5, 0.95, 0.05],
        ap_confidence_floor=0.001,
        average_precision="101 point interpolated",
        ignored="vehicle",
        low_luminance="mean gray level < 75 on 0-255",
        size_px2=[1024, 9216],
        median_ms=float(np.median([r["ms"] for r in records[1:]])),
    )
    (dest / "settings.json").write_text(json.dumps(meta, indent=2))
    (dest / "raw.json").write_text(json.dumps(records))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--width", type=int, default=320)
    parser.add_argument("--tiles", action="store_true")
    a = parser.parse_args()
    if a.weights:
        import torch
        from ultralytics import YOLO

        model = YOLO(a.weights).model.eval().fuse(verbose=False).cuda().half()
        assert list(model.names.values()) == list(CLASSES)

        @torch.inference_mode()
        def predict(arr):
            x = torch.as_tensor(arr, device="cuda").permute(2, 0, 1)[None].half() / 255
            return [t.float().cpu().numpy() for t in model(x)[1]]

        meta = {"weights": digest(a.weights), "device": "CUDA"}
    else:
        model = Native(Path(__file__).resolve().parent)
        predict = model.heads
        meta = {"weights": model.info["checkpoint"], "device": "Pi 3 NCNN"}
    wh = (a.width, {320: 192, 416: 256, 640: 384, 960: 576}[a.width])
    meta["input_wh"] = wh
    meta["tiles"] = a.tiles
    if a.tiles:
        from roadsigns import tile_boxes

        assert a.weights and a.width == 960

        def detect(im, target, threshold):
            resize, affine = letterbox(im, target)
            return decode(predict(np.array(resize)), im.size, affine, threshold)

    records = []
    for path in sorted((a.dataset / "images/test").glob("*.jpg")):
        im = Image.open(path).convert("RGB")
        width, height = im.size
        gt = []
        for line in (a.dataset / "labels/test" / (path.stem + ".txt")).read_text().splitlines():
            c, x, y, w, h = map(float, line.split())
            if c < 5:
                gt.append([int(c), [(x - w / 2) * width, (y - h / 2) * height, w * width, h * height]])
        t = time.monotonic()
        small, tr = letterbox(im, wh)
        rows = (
            tile_boxes(im, detect, 0.001)
            if a.tiles
            else decode(predict(np.array(small)), im.size, tr, 0.001)
        )
        preds = [[r.kind, list(r.box), r.confidence] for r in rows if r.kind < 5]
        ms = 1000 * (time.monotonic() - t)
        records.append(
            dict(
                source=path.name,
                truth=gt,
                predicted=preds,
                ms=ms,
                light="low_luminance" if np.array(small.convert("L")).mean() < 75 else "other_luminance",
            )
        )
        if len(records) % 50 == 0:
            print(len(records), flush=True)
    assert len(records) == 313
    score(records, a.out, meta)
    print("Scored", len(records), flush=True)
