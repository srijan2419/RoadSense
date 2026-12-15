"""Capture the Pi's USB camera over the existing encrypted SSH session."""

from pathlib import Path
import json
import os
import subprocess
import threading
import time

import cv2
import numpy as np

CONFIG = Path(os.environ.get("ROADSENSE_SSH", Path.home() / ".ssh" / "roadsense_pi.conf"))
BASE = [
    "ssh",
    "-T",
    "-F",
    str(CONFIG),
    "-o",
    "BatchMode=yes",
    "-o",
    "ServerAliveInterval=5",
    "-o",
    "ServerAliveCountMax=2",
    "roadsense-pi",
]
LIVE = (
    "timeout 905 ffmpeg -v error -nostdin -f v4l2 -input_format mjpeg -video_size 1280x720 "
    "-framerate 30 -i /dev/video0 -c:v copy -bsf:v \"noise=drop='mod(n,3)'\" -f mjpeg pipe:1"
)


def pi_frame(camera, second, width, signs=False):
    if width not in (256, 320, 416, 512) or not 0 <= second <= 62.5:
        raise ValueError("Invalid size or timestamp")
    args = (
        "cd ~/roadsense/demo && OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 "
        "PYTHONPATH=../bench/runtime timeout 30 python3 edge.py --json "
        f"--second {float(second):.3f} --width {int(width)}"
    )
    if camera:
        args += " --camera"
    elif signs:
        args += " --signs"
    res = subprocess.run([*BASE, args], stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=45)
    if res.returncode:
        raise RuntimeError(
            "Pi inference failed. Check SSH access, the installed model and camera availability."
        )
    return json.loads(res.stdout)


def jpegs(stream):
    data = bytearray()
    while chunk := stream.read1(65536):
        data.extend(chunk)
        while True:
            start = data.find(b"\xff\xd8")
            if start < 0:
                break
            end = data.find(b"\xff\xd9", start + 2)
            if end < 0:
                break
            yield bytes(data[start : end + 2])
            del data[: end + 2]
        if len(data) > 8_000_000:
            raise RuntimeError("Invalid MJPEG stream")


class Camera:
    """Keep the newest frame only. An idle browser releases the camera automatically."""

    def __init__(self, edge=False, clip=False, width=256, signs=False):
        self.edge = edge
        if width not in (256, 320, 416, 512):
            raise ValueError("Invalid input dimensions")
        if edge:
            remote = (
                "cd ~/roadsense/demo && OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 "
                f"PYTHONPATH=../bench/runtime timeout 905 python3 edge.py --stream --width {int(width)}"
                + (" --signs" if signs and clip else "" if clip else " --camera")
            )
        elif clip:
            remote = (
                "cd ~/roadsense/demo && timeout 905 ffmpeg -v error -nostdin -re -stream_loop -1 "
                f"-i {'signs.mp4' if signs else 'sample.mp4'} -vf fps=10 -threads 2 -q:v 3 -c:v mjpeg -f mjpeg pipe:1"
            )
        else:
            remote = LIVE
        self.cond = threading.Condition()
        self.sequence = 0
        self.frame = None
        self.done = False
        self.last_request = time.monotonic()
        self.proc = subprocess.Popen(
            [*BASE, remote], stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL
        )
        threading.Thread(target=self._read, daemon=True).start()
        threading.Thread(target=self._watch, daemon=True).start()

    def _watch(self):
        while not self.done:
            time.sleep(1)
            if time.monotonic() - self.last_request > (22 if self.edge else 10):
                self.close()

    def _read(self):
        try:
            source = self.proc.stdout if self.edge else jpegs(self.proc.stdout)
            for content in source:
                with self.cond:
                    self.sequence += 1
                    self.frame = content
                    self.cond.notify_all()
        finally:
            with self.cond:
                self.done = True
                self.cond.notify_all()
            self.proc.stdout.close()
            self.proc.wait(timeout=5)

    def next(self, previous):
        with self.cond:
            self.last_request = time.monotonic()
            self.cond.wait_for(
                lambda: self.done or self.sequence > previous, timeout=17 if self.edge else 8
            )
            if self.done or self.sequence <= previous:
                raise RuntimeError(
                    "No frames from Pi. Check power, SSH and the USB cable, then restart the camera."
                )
            seq, data = self.sequence, self.frame
        if self.edge:
            return seq, json.loads(data)
        im = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        if im is None:
            raise RuntimeError("Could not decode the webcam image")
        return seq, cv2.cvtColor(im, cv2.COLOR_BGR2RGB)

    def close(self):
        with self.cond:
            self.done = True
            self.frame = None
            self.cond.notify_all()
        if self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=4)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait(timeout=3)
