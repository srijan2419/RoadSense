"""Score the 900 full German Traffic Sign Detection Benchmark scenes on CUDA."""

from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import requests, os, time, zipfile

root = Path(os.environ["LOCALAPPDATA"]) / "RoadSense" / "signs"
archive = root / "FullIJCNN2013.zip"
size = 1661866983
url = "https://sid.erda.dk/public/archives/ff17dc924eba88d5d01a807357d6614c/FullIJCNN2013.zip"


def download():
    temp = archive.with_suffix(".partial")
    with temp.open("wb") as f:
        f.truncate(size)
    stride = 8388608

    def grab(a):
        end = min(a + stride, size) - 1
        for k in range(4):
            try:
                r = requests.get(url, headers={"Range": f"bytes={a}-{end}"}, timeout=(10, 60))
                r.raise_for_status()
                assert (
                    len(r.content) == end - a + 1
                    and r.headers["Content-Range"] == f"bytes {a}-{end}/{size}"
                )
                with temp.open("r+b") as f:
                    f.seek(a)
                    f.write(r.content)
                return
            except Exception:
                if k == 3:
                    raise
                time.sleep(1 + k)

    with ThreadPoolExecutor(7) as pool:
        for i, _ in enumerate(pool.map(grab, range(0, size, stride))):
            if i % 20 == 0:
                print(i, flush=True)
    with zipfile.ZipFile(temp) as z:
        assert z.testzip() is None
    temp.replace(archive)


import sys, io
from collections import defaultdict
import numpy as np, torch
from PIL import Image

project = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(project / "pi"))
from score_signs import score
from roadsigns import digest, letterbox, decode, tile_boxes


def run():
    if not archive.is_file():
        download()
    archive_hash = digest(archive)
    if archive_hash != "45faf2894b9fc455d14ecaa7942e976992b55ca54ee7184a2fbaf2cfef9e4c7b":
        raise ValueError("Unexpected GTSDB archive")
    detector = project / "models" / "detector" / "roadsigns.ts"
    model = torch.jit.load(str(detector), map_location="cuda").eval().half()

    @torch.inference_mode()
    def detect(im, wh, thresh):
        small, aff = letterbox(im, wh)
        arr = torch.as_tensor(np.array(small), device="cuda").permute(2, 0, 1)[None].half() / 255
        return decode([x[0].float().cpu().numpy() for x in model(arr)], im.size, aff, thresh)

    mapping = {14: 0, 13: 1, 17: 3, 27: 4, **dict.fromkeys((0, 1, 2, 3, 4, 5, 7, 8), 2)}
    gt = defaultdict(list)
    settings = {
        "archive_sha256": archive_hash,
        "model": digest(detector),
        "dataset": "GTSDB, full 900 scenes, supplementary only",
        "device": "CUDA TorchScript",
        "class_map": mapping,
    }
    modes = {"gtsdb416": (416, 416), "gtsdb640": (640, 640), "gtsdb_tiles": (960, 576)}
    records = {mode: [] for mode in modes}
    with zipfile.ZipFile(archive) as z:
        for line in z.read("FullIJCNN2013/gt.txt").decode().splitlines():
            file, *data = line.split(";")
            x, y, r, b, k = map(int, data)
            if k in mapping:
                gt[file].append([mapping[k], [x, y, r - x, b - y]])
        assert sum(map(len, gt.values())) == 560
        for i in range(900):
            filename = f"{i:05d}.ppm"
            im = Image.open(io.BytesIO(z.read("FullIJCNN2013/" + filename))).convert("RGB")
            assert im.size == (1360, 800)
            light = "low_luminance" if np.array(im.convert("L")).mean() < 75 else "other_luminance"
            for mode, wh in modes.items():
                start = time.monotonic()
                boxes = (
                    tile_boxes(im, detect, 0.001) if mode.endswith("tiles") else detect(im, wh, 0.001)
                )
                pred = [[r.kind, list(r.box), r.confidence] for r in boxes if r.kind < 5]
                records[mode].append(
                    dict(
                        source=filename,
                        truth=gt[filename],
                        predicted=pred,
                        ms=1000 * (time.monotonic() - start),
                        light=light,
                    )
                )
            if (i + 1) % 100 == 0:
                print(i + 1, flush=True)
    for mode, wh in modes.items():
        score(
            records[mode],
            project / "output" / "sign_tests" / mode,
            dict(**settings, input_wh=wh, tiles=mode.endswith("tiles")),
        )


if __name__ == "__main__":
    run()
