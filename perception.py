"""Run the five-sign detector and the original notebook network together on the laptop."""

import time, threading
import numpy as np
from PIL import Image
import cv2
import torch

from vision import Segmenter, ROOT, digest
from pi.roadsigns import Detection, annotate, letterbox, decode, choose_lead, iou


class RoadModel:
    def __init__(self, scene):
        self.scene = Segmenter(scene)
        self.device = self.scene.device
        self.lock = threading.Lock()
        weights = ROOT / "models" / "detector" / "roadsigns.ts"
        self.sha = digest(weights)
        self.net = torch.jit.load(weights, map_location=self.device).eval()
        if self.device == "cuda":
            self.net.half()
        else:
            torch.set_num_threads(4)

    @torch.inference_mode()
    def boxes(self, image, wh, threshold=0.36):
        small, tr = letterbox(image, wh)
        x = torch.as_tensor(np.array(small), device=self.device).permute(2, 0, 1)[None]
        x = x.half() if self.device == "cuda" else x.float()
        heads = [y[0].float().cpu().numpy() for y in self.net(x / 255)]
        return decode(heads, image.size, tr, threshold)

    def run(self, rgb, tracker=None, live=False, detail=False):
        with self.lock:
            t = time.monotonic()
            image = Image.fromarray(rgb)
            mask, prob = self.scene.predict(rgb, (640, 384) if live else (960, 544))
            if detail:
                from pi.roadsigns import tile_boxes

                rows = tile_boxes(image, self.boxes, 0.36)
            else:
                rows = self.boxes(image, (640, 384) if live else (960, 576))
            # Augment vehicles with the notebook's car, bus and truck pixels. Only the
            # supervised detector may supply a named sign. Never label a generic region by shape.
            candidate = np.isin(mask, [13, 14, 15]).astype(np.uint8)
            _, idx, stats, _ = cv2.connectedComponentsWithStats(candidate, connectivity=8)
            for j, (x, y, w, h, n) in enumerate(stats[1:], 1):
                if n < max(160, mask.size * 0.001) or n < 0.32 * w * h or not 0.48 < w / h < 3.8:
                    continue
                box = tuple(map(int, (x, y, w, h)))
                if any(r.kind == 5 and iou(r.box, box) > 0.25 for r in rows):
                    continue
                values = prob[y : y + h, x : x + w][idx[y : y + h, x : x + w] == j]
                if values.mean() > 0.68:
                    rows.append(Detection(5, box, float(values.mean())))
            rows.sort(key=lambda r: -r.confidence)
            if tracker:
                rows = tracker.update(rows)
            choose_lead(rows, image.size)
            out = annotate(image, rows)
            return np.array(out), rows, 1000 * (time.monotonic() - t)
