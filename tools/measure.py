"""Save the notebook's raw pixel and component metrics on its reserved split."""

import argparse
import csv
from hashlib import file_digest
import json
from pathlib import Path
import sys
from zipfile import ZipFile

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vision import NAMES, ROOT, Segmenter, fit, digest

BINS = (("small 40-200 px", 40, 200), ("medium 200-1000 px", 200, 1000), ("large >1000 px", 1000, 10**9))


def component_counts(stats, truth, prediction):
    """Cell 19 uses different overlap thresholds for truth and predicted components."""
    for cid in (6, 7):
        counts = stats[NAMES[cid]]
        for source, target, is_truth in ((truth, prediction, True), (prediction, truth, False)):
            _, ids, areas, _ = cv2.connectedComponentsWithStats(
                (source == cid).astype(np.uint8), connectivity=8
            )
            for idx, (x, y, w, h, area) in enumerate(areas[1:], 1):
                if area < 40:
                    continue
                part = ids[y : y + h, x : x + w] == idx
                ratio = (target[y : y + h, x : x + w][part] == cid).mean()
                if is_truth:
                    bucket = next(label for label, lo, hi in BINS if lo <= area < hi)
                    pair = counts["recall_by_size"][bucket]
                    pair[0] += int(ratio >= 0.5)
                else:
                    pair = counts["precision"]
                    pair[0] += int(ratio >= 0.3)
                pair[1] += 1


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("archive", type=Path)
    parser.add_argument("run", type=Path)
    parser.add_argument("--out", type=Path, default=ROOT / "output")
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    config = json.loads((args.run / "config.json").read_text())
    with args.archive.open("rb") as f:
        assert file_digest(f, "sha256").hexdigest() == config["data"]
    split = json.loads((args.run / "split.json").read_text())
    items = split["test"]
    assert len(items) == 500
    ids = {Path(i).stem for i, m, s in items}
    assert not ids.intersection(Path(i).stem for i, m, s in split["train"] + split["val"])
    net = Segmenter(args.run / "scene_deeplabv3plus.pt")
    cm = np.zeros((19, 19), np.int64)
    mismatched = []
    components = {
        NAMES[c]: dict(recall_by_size={key: [0, 0] for key, _, _ in BINS}, precision=[0, 0])
        for c in (6, 7)
    }
    with ZipFile(args.archive) as z, torch.inference_mode():
        for idx, (im, ma, _) in enumerate(items):
            rgb = cv2.cvtColor(cv2.imdecode(np.frombuffer(z.read(im), np.uint8), 1), cv2.COLOR_BGR2RGB)
            mask = cv2.imdecode(np.frombuffer(z.read(ma), np.uint8), 0)
            if mask.shape != rgb.shape[:2]:
                mismatched.append(im)
                mask = cv2.resize(mask, (rgb.shape[1], rgb.shape[0]), interpolation=cv2.INTER_NEAREST)
            # Test pixels in the notebook's evaluation box. Exclude empty padding from all counts.
            padded, h, w = fit(rgb, (1280, 736))
            if (h, w) != mask.shape:
                mask = cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST)
            padded = cv2.copyMakeBorder(
                padded,
                0,
                736 - padded.shape[0],
                0,
                1280 - padded.shape[1],
                cv2.BORDER_CONSTANT,
                value=(123, 116, 103),
            )
            x = torch.as_tensor(padded, device=net.device)
            x = ((x.float() / 255 - net.mean) / net.std).permute(2, 0, 1)[None]
            with torch.autocast(net.device, enabled=net.device == "cuda"):
                a = net.model(x).float().softmax(1)
                b = net.model(x.flip(-1)).float().softmax(1).flip(-1)
                pred = (a + b)[0, :, :h, :w].argmax(0).cpu().numpy()
            valid = mask != 255
            cm += np.bincount(19 * mask[valid].astype(np.int64) + pred[valid], minlength=361).reshape(
                19, 19
            )
            # Cells 18-19 drop mismatches and disable flip TTA for component counting.
            if im not in mismatched:
                if (h, w) == rgb.shape[:2] and padded.shape[:2] == (
                    (h + 31) // 32 * 32,
                    (w + 31) // 32 * 32,
                ):
                    single = a[0, :, :h, :w].argmax(0).cpu().numpy()
                    truth = mask
                else:
                    single, _ = net.predict(rgb)
                    truth = cv2.imdecode(np.frombuffer(z.read(ma), np.uint8), 0)
                component_counts(components, truth, single)
            if (idx + 1) % 100 == 0:
                print(idx + 1, flush=True)
    tp = cm.diagonal()
    gt, pr = cm.sum(1), cm.sum(0)
    iou = tp / np.maximum(gt + pr - tp, 1)
    with (args.out / "test_pixels.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            ["class", "ground_truth_pixels", "predicted_pixels", "iou", "dice", "precision", "recall"]
        )
        for i, name in enumerate(NAMES):
            writer.writerow(
                [
                    name,
                    gt[i],
                    pr[i],
                    iou[i],
                    2 * tp[i] / max(gt[i] + pr[i], 1),
                    tp[i] / max(pr[i], 1),
                    tp[i] / max(gt[i], 1),
                ]
            )
    result = dict(
        model_sha256=net.sha,
        archive_sha256=config["data"],
        split_sha256=digest(args.run / "split.json"),
        count=len(items),
        resized_truth=mismatched,
        ignore=255,
        horizontal_flip_tta=True,
        pixel_accuracy=float(tp.sum() / cm.sum()),
        mean_iou=float(iou[gt > 0].mean()),
        classes=NAMES,
        cm_truth_rows_prediction_columns=cm.tolist(),
    )
    (args.out / "test_pixels.json").write_text(json.dumps(result, indent=2))
    raw = dict(
        model_sha256=net.sha,
        count=len(items) - len(mismatched),
        excluded=mismatched,
        horizontal_flip_tta=False,
        pair_order=["hits", "total"],
        classes=components,
    )
    (args.out / "object_results.json").write_text(json.dumps(raw, indent=2))
    print("Wrote test split data for", len(items), "pairs")


if __name__ == "__main__":
    main()
