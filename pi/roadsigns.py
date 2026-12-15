"""Shared YOLO box decoding, temporal confirmation and display for the Pi and laptop."""

from dataclasses import dataclass, asdict
from functools import lru_cache
from pathlib import Path
import time, hashlib, json
import numpy as np
from PIL import Image, ImageDraw, ImageFont

CLASSES = ("STOP", "YIELD", "SPEED LIMIT", "NO ENTRY", "PEDESTRIAN CROSSING", "VEHICLE")
COLORS = ("#FF735E", "#FFCD52", "#A3D9FF", "#FF9077", "#FFE477", "#54E9BE")
STRIDES = (8, 16, 32)


def digest(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


@dataclass
class Detection:
    kind: int
    box: tuple
    confidence: float
    track: int = 0
    hits: int = 1
    missed: int = 0
    lead: bool = False

    @property
    def name(self):
        return CLASSES[self.kind]

    def public(self):
        return dict(**asdict(self), name=self.name)


def iou(a, b):
    x, y, w, h = a
    l, t, r, s = b
    cross = max(0, min(x + w, l + r) - max(x, l)) * max(0, min(y + h, t + s) - max(y, t))
    return cross / max(1, w * h + r * s - cross)


def choose_lead(rows, shape):
    w, h = shape
    candidates = []
    for row in rows:
        row.lead = False
        if row.kind != 5:
            continue
        x, y, b, d = row.box
        offset = abs((x + b / 2) / w - 0.5)
        bottom = (y + d) / h
        if 0.42 < bottom <= 1.01 and offset < 0.085 + 0.26 * (bottom - 0.42) and b / w > 0.027:
            candidates.append((bottom - offset * 1.75 + b / w * 0.15, row))
    if candidates:
        max(candidates, key=lambda item: item[0])[1].lead = True
    return rows


class Tracks:
    def __init__(self):
        self.rows = []
        self.serial = 0

    def update(self, rows):
        old = self.rows.copy()
        self.rows = []
        for r in rows:
            prev = max(
                (p for p in old if p.kind == r.kind), key=lambda p: iou(p.box, r.box), default=None
            )
            if prev is not None and iou(prev.box, r.box) > 0.20:
                r.track = prev.track
                r.hits = prev.hits + 1
                old.remove(prev)
            else:
                self.serial += 1
                r.track = self.serial
            self.rows.append(r)
        for r in old:
            r.missed += 1
            if r.missed < 4:
                self.rows.append(r)
        return [r for r in rows if r.hits >= 2 or r.confidence >= 0.64]


def tile_boxes(im, detect, threshold):
    """Inspect overlapping image tiles. Detections are mapped back to the full image."""
    W, H = im.size
    rows = detect(im, (960, 576), threshold)
    length = min(min(W, H), max(256, round(max(W, H) / 3.2)))
    if length < 80 or max(W, H) < 512:
        return rows

    def starts(span):
        n = 1 + int(np.ceil((span - length) / (0.78 * length)))
        return np.linspace(0, span - length, num=min(7, n)).round().astype(int).tolist()

    for x in starts(W):
        for y in starts(H):
            tile = im.crop((x, y, x + length, y + length))
            for r in detect(tile, (640, 640), threshold):
                if r.kind == 5:
                    continue
                l, t, w, h = r.box
                if (l <= 2 and x > 0) or (t <= 2 and y > 0):
                    continue
                if (l + w >= length - 2 and x + length < W) or (t + h >= length - 2 and y + length < H):
                    continue
                r.box = (l + x, t + y, w, h)
                rows.append(r)
    result = []
    for row in sorted(rows, key=lambda it: -it.confidence):
        if not any((r.kind == 5) == (row.kind == 5) and iou(row.box, r.box) > 0.4 for r in result):
            result.append(row)
        if len(result) > 99:
            break
    return result


def letterbox(im, wh):
    sw, sh = im.size
    w, h = wh
    scale = min(w / sw, h / sh)
    nw, nh = round(sw * scale), round(sh * scale)
    x, y = (w - nw) // 2, (h - nh) // 2
    resized = im.resize((nw, nh), Image.Resampling.BILINEAR)
    canvas = Image.new("RGB", (w, h), (114, 114, 114))
    canvas.paste(resized, (x, y))
    return canvas, (x, y, scale)


def decode(heads, source, transform, threshold=0.36):
    width, height = source
    left, top, scale = transform
    raw = []
    for stride, head in zip(STRIDES, heads):
        if head.ndim == 4:
            head = head[0]
        if head.shape[0] != 70:
            raise ValueError("Expected six classes and four 16-bin distributions")
        logits = head[64:]
        conf = logits.max(0)
        yy, xx = np.nonzero(conf >= np.log(threshold / (1 - threshold)))
        if not len(xx):
            continue
        kinds = logits[:, yy, xx].argmax(0)
        strength = 1 / (1 + np.exp(-conf[yy, xx]))
        dist = head[:64, yy, xx].T.reshape(-1, 4, 16)
        weights = np.exp(dist - dist.max(-1, keepdims=True))
        distances = (weights @ np.arange(16, dtype=np.float32)) / weights.sum(-1)
        d0, d1, d2, d3 = distances.T
        xyxy = np.stack([xx + 0.5 - d0, yy + 0.5 - d1, xx + 0.5 + d2, yy + 0.5 + d3], axis=-1) * stride
        xyxy = (xyxy - [left, top, left, top]) / scale
        xyxy = np.clip(np.rint(xyxy), 0, [width, height, width, height]).astype(int)
        for idx in np.argsort(-strength)[:350]:
            x, y, a, b = map(int, xyxy[idx])
            if min(a - x, b - y) >= 4:
                raw.append(Detection(int(kinds[idx]), (x, y, a - x, b - y), float(strength[idx])))
    keep = []
    for r in sorted(raw, key=lambda v: -v.confidence):
        if any((r.kind == 5) == (s.kind == 5) and iou(r.box, s.box) > 0.44 for s in keep):
            continue
        keep.append(r)
        if len(keep) >= 70:
            break
    return keep


@lru_cache(None)
def font(size):
    for path in ["C:/Windows/Fonts/seguisb.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"]:
        if Path(path).exists():
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


def annotate(image, rows):
    out = image.copy()
    d = ImageDraw.Draw(out)
    W, H = image.size
    s = max(12, round(W / 60))
    f = font(s)
    placed = []
    for r in sorted(rows, key=lambda item: (item.kind == 5, -item.confidence)):
        if r.kind == 5 and not r.lead:
            continue
        color = COLORS[r.kind]
        x, y, w, h = r.box
        tag = ("LEAD VEHICLE" if r.lead else r.name) + f"  {r.confidence:.0%}"
        d.rectangle((x, y, x + w - 1, y + h - 1), outline=color, width=max(2, W // 385))
        tw = min(W, round(d.textlength(tag, font=f)) + 16)
        th = s + 11
        x0 = max(0, min(x, W - tw))
        for yy in [y - th, y + h, y - 2 * th - 3, y + h + th + 3, 0]:
            if yy < 0 or yy + th > H:
                continue
            if any(yy < b + th and b < yy + th and x0 < a + c and a < x0 + tw for a, b, c in placed):
                continue
            d.rectangle((x0, yy, x0 + tw, yy + th), fill=color)
            d.text((x0 + 7, yy + th // 2 - 1), tag, font=f, fill="#081827", anchor="lm")
            placed.append((x0, yy, tw))
            break
    return out


class Native:
    def __init__(self, directory):
        import ncnn

        self.nc = ncnn
        self.info = json.loads((directory / "detector.json").read_text())
        if self.info["names"] != list(CLASSES):
            raise ValueError("Sign class order")
        self.net = ncnn.Net()
        self.net.opt.num_threads = 4
        self.net.opt.use_vulkan_compute = False
        for ext, load in [("param", self.net.load_param), ("bin", self.net.load_model)]:
            path = directory / ("detector." + ext)
            if digest(path) != self.info[ext] or load(str(path)) != 0:
                raise ValueError("Invalid exported detector")

    def heads(self, im):
        mat = self.nc.Mat.from_pixels(
            np.ascontiguousarray(im), self.nc.Mat.PixelType.PIXEL_RGB, im.shape[1], im.shape[0]
        )
        mat.substract_mean_normalize([], [1 / 255] * 3)
        ex = self.net.create_extractor()
        if ex.input("in0", mat):
            raise ValueError("Input rejected")
        out = []
        for i in range(3):
            rc, x = ex.extract(f"out{i}")
            if rc:
                raise RuntimeError("Missing detector output")
            out.append(np.array(x))
        return out

    def predict(self, im, width, tracker=None):
        wh = (width, {160: 96, 256: 160, 320: 192, 416: 256, 512: 320, 640: 384}[width])
        t = time.monotonic()
        small, transform = letterbox(im, wh)
        rows = decode(self.heads(np.asarray(small)), im.size, transform)
        if tracker:
            rows = tracker.update(rows)
        choose_lead(rows, im.size)
        return annotate(im, rows), rows, time.monotonic() - t
