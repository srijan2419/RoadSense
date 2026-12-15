"""Record an actual Pi replay, retaining the update timing measured on the Pi."""

import base64
import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from camera import BASE
from render import compose, layout
from vision import ROOT, digest


def decode(raw):
    data = np.frombuffer(base64.b64decode(raw), np.uint8)
    return cv2.cvtColor(cv2.imdecode(data, 1), cv2.COLOR_BGR2RGB)


def main():
    out = ROOT / "output"
    out.mkdir(exist_ok=True)
    model = digest(ROOT / "models/detector/roadsigns.ts")
    cmd = (
        "cd ~/roadsense/demo && OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 "
        "PYTHONPATH=../bench/runtime timeout 110 python3 edge.py --stream --record --signs --width 320"
    )
    print("Capturing Pi replay...", flush=True)
    data = subprocess.run([*BASE, cmd], check=True, stdout=subprocess.PIPE, timeout=125).stdout
    rows = [json.loads(line) for line in data.splitlines()]
    assert len(rows) > 1 and all(r["model"] == model for r in rows)
    assert all(a["n"] < b["n"] and a["ready"] < b["ready"] for a, b in zip(rows, rows[1:]))
    assert rows[-1]["n"] == 300, "Incomplete 10 Hz photo stream"
    start = rows[0]["ready"]
    fps = 15
    for row in rows:
        row["display_s"] = round(row.pop("ready") - start, 5)
    # Hold the final result for one second. The output clock starts with the first prediction.
    stops = [round(r["display_s"] * fps) for r in rows[1:]]
    total = stops[-1] + fps
    base = layout("Raspberry Pi 3 CPU", edge=True)
    partial = out / "pi-rendering.mp4"
    dest = out / "RoadSense-Pi.mp4"
    cmd = [
        "ffmpeg",
        "-nostdin",
        "-v",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        "1920x818",
        "-r",
        str(fps),
        "-i",
        "pipe:0",
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-threads",
        "4",
        "-crf",
        "16",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(partial),
    ]
    encoder = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    count = 0
    try:
        for row, stop in zip(rows, stops + [total]):
            original = decode(row.pop("input"))
            overlay = decode(row.pop("jpeg"))
            del row["model"]
            assert original.shape == overlay.shape == (360, 640, 3)
            for i in range(count, stop):
                frame = compose(base, original, overlay, [], i, total, fps, pi_result=row)
                encoder.stdin.write(memoryview(frame))
            for n in range(5):
                if count <= int((3 + n * 6) * fps) < stop:
                    cv2.imwrite(
                        str(out / f"Pi-sign-{n + 1}.jpg"), cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
                    )
            count = stop
    finally:
        encoder.stdin.close()
        rc = encoder.wait(timeout=45)
    if rc:
        raise RuntimeError("Pi recording failed to encode")
    partial.replace(dest)
    report = dict(
        model_sha256=model,
        device="Raspberry Pi 3 Model B CPU",
        runtime="NCNN",
        input_wh=[320, 192],
        source="signs.mp4",
        source_sample_hz=10,
        outputs=len(rows),
        updates=rows,
        timing_origin="first completed inference",
        last_hold_s=1,
        video_sha256=digest(dest),
        encoded_frames=total,
        encoded_fps=fps,
    )
    (out / "pi-replay.json").write_text(json.dumps(report, indent=2))
    print(f"Recorded {len(rows)} Pi updates, {count} encoded frames", flush=True)


if __name__ == "__main__":
    main()
