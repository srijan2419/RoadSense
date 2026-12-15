"""Frame pipeline for the notebook's 19-class DeepLabV3+ model. All images here are RGB."""

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import threading
import time

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
META = json.loads((ROOT / "scene_meta.json").read_text())
NAMES = META["names"]
LABELS = {6: "Light", 7: "Sign"}
COLORS = {
    0: (68, 124, 248),
    6: (76, 240, 182),
    7: (255, 197, 63),
    11: (251, 122, 178),
    12: (251, 122, 178),
    13: (129, 198, 255),
    14: (129, 198, 255),
    15: (129, 198, 255),
}
PAD = (123, 116, 103)
PALETTE = np.zeros((256, 3), dtype=np.uint8)
for key, color in COLORS.items():
    PALETTE[key] = color
cv2.setNumThreads(2)


def digest(path):
    with Path(path).open("rb") as fp:
        return hashlib.file_digest(fp, "sha256").hexdigest()


def fit(rgb, size):
    """Aspect-preserving resize followed by right/bottom padding, as in notebook section 6."""
    h, w = rgb.shape[:2]
    scale = min(size[0] / w, size[1] / h, 2.0)
    sw, sh = max(1, round(w * scale)), max(1, round(h * scale))
    if (sw, sh) != (w, h):
        rgb = cv2.resize(rgb, (sw, sh), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
    return cv2.copyMakeBorder(rgb, 0, (-sh) % 32, 0, (-sw) % 32, cv2.BORDER_CONSTANT, value=PAD), sh, sw


class Segmenter:
    def __init__(self, path, device=None):
        import torch
        import segmentation_models_pytorch as smp

        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.sha = digest(path)
        self.lock = threading.Lock()
        if (
            META["encoder"] != "resnet34"
            or META["classes"] != 19
            or NAMES[6:8] != ["traffic light", "traffic sign"]
        ):
            raise ValueError("Unexpected notebook metadata")
        self.model = smp.DeepLabV3Plus(META["encoder"], encoder_weights=None, classes=19)
        self.model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True), strict=True)
        self.model.eval().to(self.device, memory_format=torch.channels_last)
        self.mean = torch.tensor([0.485, 0.456, 0.406], device=self.device)
        self.std = torch.tensor([0.229, 0.224, 0.225], device=self.device)

    def predict(self, rgb, size=(1280, 736)):
        torch = self.torch
        small, sh, sw = fit(rgb, size)
        with self.lock, torch.inference_mode():
            image = torch.from_numpy(small).to(self.device)
            x = ((image.float() / 255 - self.mean) / self.std).permute(2, 0, 1)[None]
            with torch.autocast(self.device, enabled=self.device == "cuda"):
                logits = self.model(x)
            p = logits.float().softmax(1)[:, :, :sh, :sw]
            if (sh, sw) != rgb.shape[:2]:
                p = torch.nn.functional.interpolate(
                    p, rgb.shape[:2], mode="bilinear", align_corners=False
                )
            confidence, mask = p[0].max(0)
            return mask.byte().cpu().numpy(), confidence.cpu().numpy()


@dataclass
class Region:
    kind: int
    box: tuple
    confidence: float
    track: int = 0
    hits: int = 1
    missed: int = 0


def objects(mask, confidence):
    found = []
    for cid in LABELS:
        count, ids, stats, _ = cv2.connectedComponentsWithStats(
            (mask == cid).astype(np.uint8), connectivity=8
        )
        for j in range(1, count):
            x, y, w, h, area = map(int, stats[j])
            if area < max(20, int(2e-5 * mask.size)):
                continue
            pixels = ids[y : y + h, x : x + w] == j
            score = confidence[y : y + h, x : x + w][pixels].mean()
            found.append(Region(cid, (x, y, w, h), float(score)))
    return found


def overlap(a, b):
    x, y, w, h = a
    u, v, r, s = b
    cross = max(0, min(x + w, u + r) - max(x, u)) * max(0, min(y + h, v + s) - max(y, v))
    return cross / max(1, w * h + r * s - cross)


class Tracker:
    """Match regions of one class by overlap. Each camera session has its own history."""

    def __init__(self):
        self.tracks = {}
        self.next_id = 1

    def update(self, regions):
        pending = dict(self.tracks)
        self.tracks = {}
        for reg in regions:
            score, tid = max(
                ((overlap(t.box, reg.box), key) for key, t in pending.items() if t.kind == reg.kind),
                default=(0, 0),
            )
            if score >= 0.3:
                reg.track = tid
                reg.hits = pending.pop(tid).hits + 1
            else:
                reg.track = self.next_id
                self.next_id += 1
            self.tracks[reg.track] = reg
        for key, t in pending.items():
            t.missed += 1
            if t.missed <= 4:
                self.tracks[key] = t
        return [r for r in regions if r.hits >= 2]


def paint(rgb, mask, regions):
    tint = PALETTE[mask]
    out = cv2.addWeighted(rgb, 0.58, tint, 0.42, 0)
    unchanged = cv2.inRange(tint, (0, 0, 0), (0, 0, 0))
    cv2.copyTo(rgb, unchanged, out)
    placed = []
    for region in sorted(regions, key=lambda r: -r.confidence):
        x, y, w, h = region.box
        color = COLORS[region.kind]
        cv2.rectangle(out, (x - 3, y - 3), (x + w + 3, y + h + 3), color, 2, cv2.LINE_AA)
        tag = LABELS[region.kind] + (f" #{region.track}" if region.track else "")
        width = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.59, 2)[0][0] + 16
        left = max(0, min(x - 4, out.shape[1] - width))
        for top in (y - 33, y + h + 5, y - 64, y + h + 36):
            if top < 0 or top + 28 >= out.shape[0]:
                continue
            if any(a < left + width and left < a + b and abs(top - c) < 29 for a, b, c in placed):
                continue
            cv2.rectangle(out, (left, top), (left + width, top + 27), color, -1)
            cv2.putText(
                out,
                tag,
                (left + 8, top + 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.59,
                (11, 24, 36),
                2,
                cv2.LINE_AA,
            )
            placed.append((left, width, top))
            break
    return out


def process(net, rgb, tracker=None, size=(1280, 736)):
    start = time.perf_counter()
    mask, confidence = net.predict(rgb, size)
    ms = (time.perf_counter() - start) * 1000
    regions = objects(mask, confidence)
    if tracker is not None:
        regions = tracker.update(regions)
    drawn = paint(rgb, mask, regions)
    return drawn, regions, ms
