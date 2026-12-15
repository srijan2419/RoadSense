"""RoadSense Pi 3 inference. The laptop need not participate in this computation."""

import argparse
import base64
import io
import json
from pathlib import Path
import resource
import subprocess
import threading
import time

from roadsigns import Native, Tracks
from PIL import Image

BASE = Path(__file__).resolve().parent


def frame(camera, seconds, signs=False):
    source = (
        [
            "-f",
            "v4l2",
            "-input_format",
            "mjpeg",
            "-video_size",
            "640x360",
            "-framerate",
            "30",
            "-i",
            "/dev/video0",
            "-ss",
            "0.35",
        ]
        if camera
        else ["-ss", str(seconds), "-i", str(BASE / ("signs.mp4" if signs else "sample.mp4"))]
    )
    cmd = [
        "ffmpeg",
        "-nostdin",
        "-v",
        "error",
        *source,
        "-frames:v",
        "1",
        "-f",
        "image2pipe",
        "-vcodec",
        "ppm",
        "-",
    ]
    data = subprocess.check_output(cmd, timeout=10)
    return Image.open(io.BytesIO(data)).convert("RGB")


def encode(im, fmt):
    buf = io.BytesIO()
    im.save(buf, format=fmt, quality=91)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def stream(net, camera, width, record=False, signs=False):
    """Run capture, preprocessing, inference and rendering entirely on the Pi."""
    # Drain the input continuously. Do not let slow inference accumulate old frames.
    source = (
        [
            "-f",
            "v4l2",
            "-input_format",
            "mjpeg",
            "-video_size",
            "640x360",
            "-framerate",
            "30",
            "-i",
            "/dev/video0",
            "-c:v",
            "copy",
        ]
        if camera
        else [
            "-re",
            "-stream_loop",
            "0" if record else "-1",
            "-i",
            str(BASE / ("signs.mp4" if signs else "sample.mp4")),
            "-vf",
            "fps=10",
            "-q:v",
            "3",
            "-c:v",
            "mjpeg",
            "-threads",
            "2",
        ]
    )
    p = subprocess.Popen(
        ["ffmpeg", "-nostdin", "-v", "error", *source, "-f", "mjpeg", "pipe:1"], stdout=subprocess.PIPE
    )
    latest = [0, None]
    cond = threading.Condition()
    ended = threading.Event()

    def consume():
        buf = bytearray()
        while chunk := p.stdout.read1(32768):
            buf.extend(chunk)
            while True:
                i = buf.find(b"\xff\xd8")
                j = buf.find(b"\xff\xd9", i + 2)
                if i < 0 or j < 0:
                    break
                with cond:
                    latest[:] = [latest[0] + 1, bytes(buf[i : j + 2])]
                    cond.notify_all()
                del buf[: j + 2]
            if len(buf) > 8_000_000:
                return
        ended.set()
        with cond:
            cond.notify_all()

    reader = threading.Thread(target=consume, daemon=True)
    reader.start()
    tracker = Tracks()
    n = 0
    try:
        for _ in range(9000):
            with cond:
                if not cond.wait_for(lambda: latest[0] > n or ended.is_set(), timeout=5):
                    raise RuntimeError("No frames")
                if latest[0] <= n:
                    if record and p.wait(timeout=4) == 0:
                        break
                    raise RuntimeError("Capture ended unexpectedly")
                n, raw = latest
            im = Image.open(io.BytesIO(raw)).convert("RGB")
            view, rows, elapsed = net.predict(im, width, tracker)
            print(
                json.dumps(
                    {
                        "model": net.info["model"],
                        "n": n,
                        "ms": round(elapsed * 1000, 1),
                        "regions": [r.public() for r in rows],
                        "jpeg": encode(view, "JPEG"),
                        **(
                            {"input": base64.b64encode(raw).decode("ascii"), "ready": time.monotonic()}
                            if record and not camera
                            else {}
                        ),
                    }
                ),
                flush=True,
            )
    except BrokenPipeError:
        pass
    finally:
        if p.poll() is None:
            p.terminate()
        try:
            p.wait(timeout=3)
        except subprocess.TimeoutExpired:
            p.kill()
            p.wait()
        reader.join(timeout=2)
        p.stdout.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--camera", action="store_true")
    parser.add_argument("--second", type=float, default=14.0)
    parser.add_argument("--width", type=int, choices=[256, 320, 416, 512], default=320)
    parser.add_argument("--signs", action="store_true")
    parser.add_argument("--stream", action="store_true")
    parser.add_argument(
        "--record", action="store_true", help="Include the original frame for one pass of the drive clip"
    )
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--count", type=int, default=1)
    args = parser.parse_args()
    if args.record and (args.camera or not args.stream):
        parser.error("Recording is available for the drive video stream only.")
    net = Native(BASE)
    if args.stream:
        stream(net, args.camera, args.width, args.record, args.signs)
        return
    for n in range(args.count):
        im = frame(args.camera, (args.second + n) % (30 if args.signs else 62.66), args.signs)
        view, rows, seconds = net.predict(im, args.width)
        report = {
            "model": net.info["model"],
            "device": "Pi 3 CPU",
            "width": args.width,
            "source": "camera" if args.camera else "signs" if args.signs else "clip",
            "inference_ms": round(1000 * seconds, 1),
            "regions": [r.public() for r in rows],
            "peak_mib": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1),
        }
        if args.json:
            report.update(original=encode(im, "JPEG"), overlay=encode(view, "JPEG"))
        elif not args.camera:
            view.save(BASE / "overlay.jpg", quality=94)
        print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
