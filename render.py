"""Test A. Process each frame once, log the raw observations and make an H.264 replay."""

import argparse
import csv
import json
from pathlib import Path
import subprocess
import time

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from vision import ROOT, digest
from perception import RoadModel
from pi.roadsigns import Tracks
import torch

INK = (11, 21, 34)
TEXT = (242, 248, 255)
MUTED = (153, 176, 199)
MINT = (88, 234, 188)


def font(size, weight="normal"):
    names = {"normal": "segoeui", "bold": "segoeuib", "medium": "seguisb", "mono": "consola"}
    suffix = "-Bold" if weight in ["bold", "medium"] else ""
    for path in [
        Path("C:/Windows/Fonts") / (names[weight] + ".ttf"),
        Path("/usr/share/fonts/truetype/dejavu") / ("DejaVuSans" + suffix + ".ttf"),
    ]:
        if path.exists():
            return ImageFont.truetype(str(path), size)
    return ImageFont.load_default(size=size)


def layout(device, edge=False):
    im = Image.new("RGB", (1920, 818), INK)
    d = ImageDraw.Draw(im)
    d.rounded_rectangle((32, 24, 83, 75), 13, MINT)
    d.polygon([(43, 65), (52, 34), (56, 34), (50, 65)], fill=INK)
    d.polygon([(65, 65), (59, 34), (63, 34), (72, 65)], fill=INK)
    d.text((101, 47), "RoadSense", TEXT, font(38, "bold"), anchor="lm")
    heading = "FIVE SIGNS    /    PHOTO REPLAY" if edge else "TEST A    /    DAYTIME DRIVE"
    d.text((337, 51), heading, MUTED, font(20, "medium"), anchor="lm")
    d.text(
        (1888, 50),
        ("YOLOv8n    /    " if edge else "YOLOv8n + DeepLabV3+    /    ") + device,
        TEXT,
        font(21, "medium"),
        anchor="rm",
    )
    d.line((32, 98, 1888, 98), fill=(47, 63, 81), width=1)
    d.text((32, 128), "Source frame" if edge else "Drive video", TEXT, font(23, "medium"), anchor="lm")
    d.text((972, 128), "Model overlay", TEXT, font(23, "medium"), anchor="lm")
    detail = "NCNN    /    320 × 192 input" if edge else "Lead vehicle in green"
    d.text((1888, 129), detail, MUTED, font(19), anchor="rm")
    credit = (
        "Cropped photos from the Mapillary Traffic Sign Dataset"
        if edge
        else "Daytime footage by German Korb  /  Pexels"
    )
    d.text((32, 787), credit, MUTED, font(18), anchor="lm")
    footer = (
        "RECORDED ON PI    /    ORIGINAL UPDATE TIMING" if edge else "RECORDED REPLAY    /    15 FPS"
    )
    d.text((1888, 787), footer, MUTED, font(18, "medium"), anchor="rm")
    d.line((32, 754, 1888, 754), fill=(49, 66, 83), width=4)
    return np.array(im)


def compose(base, original, overlay, regions, i, total, fps, pi_result=None):
    canvas = base.copy()
    for x, frame in [(32, original), (972, overlay)]:
        cv2.resize(frame, (916, 516), dst=canvas[158:674, x : x + 916], interpolation=cv2.INTER_AREA)

    def write(msg, x, y):
        cv2.putText(canvas, msg, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.72, TEXT, 1, cv2.LINE_AA)

    sec = i / fps
    write(f"{int(sec // 60):02d}:{int(sec % 60):02d}.{int(100 * sec) % 100:02d}", 808, 137)
    signals = pi_result["regions"] if pi_result else [r.public() for r in regions]
    signs = [r for r in signals if r["kind"] < 5]
    summary = "    ".join(f"{r['name']}  {r['confidence']:.0%}" for r in signs[:3])
    if len(signs) > 3:
        summary += f"   +{len(signs) - 3}"
    cv2.putText(
        canvas,
        summary or "No confirmed target sign",
        (32, 726),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        MINT if summary else MUTED,
        2,
        cv2.LINE_AA,
    )
    if pi_result:
        write(f"Input sample   {pi_result['n']}", 1300, 725)
        write(f"Inference   {pi_result['ms']:.0f} ms", 1610, 725)
    else:
        nsign = len(signs)
        lead = next((r.track for r in regions if r.lead), None)
        write(f"Sign tracks   {nsign:02d}", 1400, 725)
        write(f"Lead   #{lead}" if lead else "Lead   --", 1670, 725)
    cv2.line(canvas, (32, 754), (32 + int(1856 * (i + 1) / total), 754), MINT, 3, cv2.LINE_AA)
    return canvas


def render(path, source, out, limit=None):
    out.mkdir(exist_ok=True, parents=True)
    net = RoadModel(path)
    device = (
        torch.cuda.get_device_name(0).replace("NVIDIA GeForce ", "") if net.device == "cuda" else "CPU"
    )
    tracker = Tracks()
    capture = cv2.VideoCapture(str(source))
    if not capture.isOpened():
        raise ValueError("Cannot open source")
    fps = capture.get(cv2.CAP_PROP_FPS)
    total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    if limit:
        total = min(total, limit)
    base = layout(device)
    dest = out / "RoadSense-drive.mp4"
    partial = out / "rendering.mp4"
    cmd = [
        "ffmpeg",
        "-nostdin",
        "-loglevel",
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
        "5",
        "-crf",
        "16",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(partial),
    ]
    enc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    timings = []
    wall = time.monotonic()
    try:
        with (
            (out / "detections.csv").open("w", newline="") as events,
            (out / "frames.csv").open("w", newline="") as log,
        ):
            writer = csv.writer(events)
            writer.writerow(
                ["frame", "source_s", "track_id", "label", "x", "y", "w", "h", "confidence", "lead"]
            )
            times = csv.writer(log)
            times.writerow(["frame", "source_s", "inference_ms", "sign_tracks", "lead_vehicles"])
            for i in range(total):
                ok, bgr = capture.read()
                if not ok:
                    raise RuntimeError(f"Missing frame {i} of {total}")
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                drawn, regions, ms = net.run(rgb, tracker)
                timings.append(ms)
                for r in regions:
                    writer.writerow(
                        [i, round(i / fps, 4), r.track, r.name, *r.box, round(r.confidence, 5), r.lead]
                    )
                times.writerow(
                    [
                        i,
                        round(i / fps, 4),
                        round(ms, 3),
                        sum(r.kind < 5 for r in regions),
                        sum(r.lead for r in regions),
                    ]
                )
                frame = compose(base, rgb, drawn, regions, i, total, fps)
                enc.stdin.write(memoryview(frame))
                if i in (min(12, total - 1), int(12 * fps), int(23 * fps), int(49 * fps), int(55 * fps)):
                    Image.fromarray(frame).save(out / f"frame-{i:04}.jpg", quality=95, subsampling=0)
                if i % 100 == 0:
                    print(f"{i + 1}/{total}", flush=True)
    finally:
        capture.release()
        enc.stdin.close()
        rc = enc.wait(timeout=45)
    if rc:
        raise RuntimeError("Video encoder failed")
    partial.replace(dest)
    report = dict(
        frames=total,
        source_fps=fps,
        duration_s=total / fps,
        source_sha256=digest(source),
        model_sha256=net.sha,
        scene_sha256=net.scene.sha,
        device=device,
        elapsed_s=time.monotonic() - wall,
        warmup_excluded=1,
        median_inference_ms=float(np.median(timings[1:])),
        p95_inference_ms=float(np.percentile(timings[1:], 95)),
        video_sha256=digest(dest),
    )
    (out / "replay.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", type=Path, default=ROOT / "models/scene_deeplabv3plus.pt")
    p.add_argument("--source", type=Path, default=ROOT / "data/drive.mp4")
    p.add_argument("--out", type=Path, default=ROOT / "output")
    p.add_argument("--limit", type=int)
    a = p.parse_args()
    render(a.model, a.source, a.out, a.limit)
