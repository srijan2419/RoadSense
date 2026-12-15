"""RoadSense Pi 3 inference. The laptop need not participate in this computation."""

import argparse
import base64
from hashlib import file_digest
import io
import json
from pathlib import Path
import resource
import subprocess
import threading
import time

import ncnn
import numpy as np
from PIL import Image, ImageOps

BASE = Path(__file__).resolve().parent
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)
TINT = {
    0: (68, 124, 248),
    6: (76, 240, 182),
    7: (255, 197, 63),
    11: (251, 122, 178),
    12: (251, 122, 178),
    13: (129, 198, 255),
    14: (129, 198, 255),
    15: (129, 198, 255),
}


def hash_file(path):
    with path.open("rb") as f:
        return file_digest(f, "sha256").hexdigest()


class Edge:
    def __init__(self):
        self.info = json.loads((BASE / "edge.json").read_text())
        self.net = ncnn.Net()
        self.net.opt.num_threads = 4
        self.net.opt.use_vulkan_compute = False
        for ext, load in (("param", self.net.load_param), ("bin", self.net.load_model)):
            path = BASE / ("scene." + ext)
            if hash_file(path) != self.info[ext] or load(str(path)) != 0:
                raise RuntimeError("Invalid model file: " + path.name)

    def run(self, x):
        mat = ncnn.Mat(np.ascontiguousarray(x)).clone()
        ex = self.net.create_extractor()
        if ex.input("in0", mat):
            raise RuntimeError("NCNN input rejected")
        rc, out = ex.extract("out0")
        y = np.array(out)
        if rc or y.shape != (19, *x.shape[1:]) or not np.isfinite(y).all():
            raise RuntimeError("Invalid network output")
        return y

    def check(self, w, h):
        x = np.linspace(-1, 1, 3 * h * w, dtype=np.float32).reshape(3, h, w)
        y = self.run(x)
        expected = np.load(BASE / f"ref{w}.npz")
        error = np.abs(y[:, ::8, ::8] - expected["scores"])
        rel = float(error.mean() / max(0.001, np.abs(expected["scores"]).mean()))
        if rel > 0.03:
            raise RuntimeError(f"Checkpoint parity failed: {rel}")
        return {"width": w, "height": h, "relative_mean_error": rel, "finite": True}

    def predict(self, image, width):
        width, height = (width, 96 if width == 160 else 192)
        small = ImageOps.contain(image, (width, height), Image.Resampling.BOX)
        padded = Image.new("RGB", (width, height), (123, 116, 103))
        padded.paste(small, (0, 0))
        x = (np.asarray(padded, dtype=np.float32) / 255 - MEAN) / STD
        t = time.monotonic()
        scores = self.run(x.transpose(2, 0, 1))
        elapsed = time.monotonic() - t
        labels = scores.argmax(0)[: small.height, : small.width].astype(np.uint8)
        # Keep class boundaries crisp when magnifying the small edge prediction.
        mask = Image.fromarray(labels).resize(image.size, Image.Resampling.NEAREST)
        rgb = np.array(image)
        ids = np.array(mask)
        for key, color in TINT.items():
            selected = ids == key
            rgb[selected] = rgb[selected] * 0.58 + np.array(color) * 0.42
        return Image.fromarray(rgb), mask, elapsed


def frame(camera, seconds):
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
        else ["-ss", str(seconds), "-i", str(BASE / "sample.mp4")]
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


def stream(net, camera, width, record=False):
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
            str(BASE / "sample.mp4"),
            "-vf",
            "fps=3",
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
    n = 0
    try:
        for _ in range(900):
            with cond:
                if not cond.wait_for(lambda: latest[0] > n or ended.is_set(), timeout=5):
                    raise RuntimeError("No frames")
                if latest[0] <= n:
                    if record and p.wait(timeout=4) == 0:
                        break
                    raise RuntimeError("Capture ended unexpectedly")
                n, raw = latest
            im = Image.open(io.BytesIO(raw)).convert("RGB")
            view, mask, elapsed = net.predict(im, width)
            ids = np.asarray(mask)
            print(
                json.dumps(
                    {
                        "model": net.info["checkpoint"],
                        "n": n,
                        "ms": round(elapsed * 1000, 1),
                        "sign_px": int((ids == 7).sum()),
                        "light_px": int((ids == 6).sum()),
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
    parser.add_argument("--width", type=int, choices=[160, 320], default=320)
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--stream", action="store_true")
    parser.add_argument(
        "--record", action="store_true", help="Include the original frame for one pass of the drive clip"
    )
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--count", type=int, default=1)
    args = parser.parse_args()
    if args.record and (args.camera or not args.stream):
        parser.error("Recording is available for the drive video stream only.")
    net = Edge()
    if args.stream:
        stream(net, args.camera, args.width, args.record)
        return
    if args.verify:
        print(json.dumps([net.check(160, 96), net.check(320, 192)]))
        return
    for n in range(args.count):
        im = frame(args.camera, (args.second + n) % 62)
        view, mask, seconds = net.predict(im, args.width)
        report = {
            "model": net.info["checkpoint"],
            "device": "Pi 3 CPU",
            "width": args.width,
            "source": "camera" if args.camera else "clip",
            "inference_ms": round(1000 * seconds, 1),
            "peak_mib": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1),
        }
        if args.json:
            report.update(
                original=encode(im, "JPEG"), overlay=encode(view, "JPEG"), mask=encode(mask, "PNG")
            )
        else:
            view.save(BASE / "overlay.jpg", quality=94)
            mask.save(BASE / "mask.png")
        print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
