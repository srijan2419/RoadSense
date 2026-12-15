"""Local release checks against a running RoadSense instance. No camera images are saved."""

import argparse
import base64
import concurrent.futures
from hashlib import sha256, file_digest
import io
import json
from pathlib import Path
from statistics import median
import time
import requests
from PIL import Image

parser = argparse.ArgumentParser()
parser.add_argument("--pi", action="store_true", help="Also run the Pi and USB webcam checks")
parser.add_argument("--out", type=Path, required=True)
args = parser.parse_args()
args.out.parent.mkdir(exist_ok=True, parents=True)
root = Path(__file__).resolve().parents[1]
base = "http://127.0.0.1:8114"
head = {"X-RoadSense": "1"}
results = {}


def health():
    r = requests.get(base + "/health", timeout=5)
    r.raise_for_status()
    return r.json()


def call(uri, **kwargs):
    r = requests.post(base + uri, headers=head, timeout=55, **kwargs)
    r.raise_for_status()
    return r


def dimensions(im):
    with Image.open(io.BytesIO(im)) as f:
        f.load()
        return f.size


def check(label, data):
    results[label] = data
    print(label, data, flush=True)
    args.out.write_text(json.dumps(results, indent=2))


state = health()
assert state["ready"] and not state["camera_active"]
with (root / "models/detector/roadsigns.ts").open("rb") as f:
    assert file_digest(f, "sha256").hexdigest() == state["model"]
check("health", state)
expected = ["STOP", "YIELD", "SPEED LIMIT", "NO ENTRY", "PEDESTRIAN CROSSING"]
for pi in [False, True] if args.pi else [False]:
    observations = []
    for i, label in enumerate(expected):
        d = (
            call("/edge", params={"signs": True, "second": i * 6 + 2, "width": 416})
            if pi
            else call("/example", params={"index": i + 1})
        ).json()
        assert d["model"] == state["model"]
        actual = [r["name"] for r in d["regions"] if r["kind"] < 5]
        assert label in actual, (i, label, actual)
        assert all(0 <= r["confidence"] <= 1 for r in d["regions"])
        assert sum(r["lead"] for r in d["regions"]) <= 1
        if pi and i == 0:
            (root / "output/pi-clip.jpg").write_bytes(base64.b64decode(d["overlay"]))
        observations.append(dict(scene=i + 1, expected=label, regions=d["regions"]))
    check("photos_pi" if pi else "photos_laptop", observations)
screen = requests.get(base + "/screen", timeout=5)
assert screen.status_code == 200 and "autoplay muted loop" in screen.text
src = requests.get(base + "/source", headers={"Range": "bytes=0-63"}, timeout=5)
assert src.status_code == 206 and len(src.content) == 64
check("clean_source_range", src.status_code)
assert requests.post(base + "/predict", headers=head, data=b"bad image", timeout=5).status_code == 422
assert requests.post(base + "/clip", headers=head, params={"second": 400}, timeout=5).status_code == 422
check("malformed_upload_and_out_of_range_second", 422)
first = call("/clip?second=15").json()
assert first["model"] == state["model"]
jpg = base64.b64decode(first["original"])
assert dimensions(jpg) == (1280, 720)
assert dimensions(base64.b64decode(first["overlay"])) == (1280, 720)
check("clip", {"size": dimensions(jpg), "inference_ms": first["inference_ms"]})


def request_once(_):
    start = time.monotonic()
    x = call("/predict", data=jpg).json()
    assert x["model"] == state["model"]
    return sha256(base64.b64decode(x["overlay"])).hexdigest(), round(
        (time.monotonic() - start) * 1000, 2
    )


with concurrent.futures.ThreadPoolExecutor(4) as pool:
    out = list(pool.map(request_once, range(16)))
assert len(set(x[0] for x in out)) == 1
check(
    "bounded_load",
    {
        "concurrency": 4,
        "completed": len(out),
        "overlay_sha256": out[0][0],
        "median_request_ms": median(x[1] for x in out),
        "max_request_ms": max(x[1] for x in out),
    },
)
if args.pi:
    for camera in (False, True):
        data = call("/edge", params={"camera": camera, "width": 320, "second": 16}).json()
        assert data["model"] == state["model"]
        for field in ("original", "overlay"):
            assert dimensions(base64.b64decode(data.pop(field))) == (640, 360)
        check("native_" + data["source"], data)
    for on_pi, clip, count in [
        (False, True, 26),
        (True, True, 30),
        (True, False, 40),
        (False, False, 40),
    ]:
        label = ("pi" if on_pi else "gpu") + ("_replay" if clip else "_webcam")
        token = call("/live/open", params=dict(on_pi=on_pi, clip=clip, width=256)).json()["token"]
        seq = []
        ms = []
        request_ms = []
        try:
            if not clip:
                assert requests.post(base + "/live/open", headers=head, timeout=5).status_code == 409
                assert (
                    requests.post(base + "/edge?camera=true", headers=head, timeout=5).status_code == 409
                )
            for i in range(count):
                before = time.monotonic()
                res = call(f"/live/{token}/frame")
                request_ms.append(round(1000 * (time.monotonic() - before), 2))
                assert dimensions(res.content) == ((640, 360) if on_pi or clip else (1280, 720))
                seq.append(int(res.headers["X-Sequence"]))
                ms.append(float(res.headers["X-Milliseconds"]))
                if i == 0:
                    start = time.monotonic()
            rate = round((count - 1) / (time.monotonic() - start), 2)
            assert all(a < b for a, b in zip(seq, seq[1:]))
            check(
                label,
                dict(
                    frames=count,
                    sequence=seq,
                    median_inference_ms=median(ms),
                    first_request_ms=request_ms[0],
                    warm_median_request_ms=median(request_ms[1:]),
                    processed_fps_warm=rate,
                ),
            )
        finally:
            call(f"/live/{token}/close")
            time.sleep(2)
        assert not health()["camera_active"]
        assert requests.post(base + f"/live/{token}/frame", headers=head, timeout=5).status_code == 410
check("completed", True)
