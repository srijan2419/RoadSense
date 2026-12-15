"""Download the exact training archive and prepare the direct-video input."""

import argparse
import hashlib
import os
from pathlib import Path
import subprocess
import requests

ROOT = Path(__file__).resolve().parents[1]
BASE = Path(os.environ.get("LOCALAPPDATA", Path.home() / ".cache")) / "RoadSense"
URL = "https://huggingface.co/datasets/dronefreak/BDD100K-Semantic-Segmentation/resolve/233ec2560094bc5fa8f3b52c05becee98a1cbbd0/legacy/bdd100k_seg_2018.zip"
CLIP = "https://www.pexels.com/download/video/4644521/"
HASH = "ca29c1a143749139da4c357290784ad4cefaf12ae4d2e586d14e71776085884d"


def download(url, out, expected=None):
    out.parent.mkdir(exist_ok=True, parents=True)
    if not out.exists():
        tmp = out.with_suffix(".partial")
        with requests.get(url, stream=True, timeout=(15, 90)) as r:
            r.raise_for_status()
            with tmp.open("wb") as f:
                for part in r.iter_content(1048576):
                    f.write(part)
        if expected:
            with tmp.open("rb") as fp:
                if hashlib.file_digest(fp, "sha256").hexdigest() != expected:
                    raise ValueError("Archive checksum mismatch")
        tmp.replace(out)
    if expected:
        with out.open("rb") as fp:
            if hashlib.file_digest(fp, "sha256").hexdigest() != expected:
                raise ValueError("Unexpected checksum for existing file")
    print(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--training", action="store_true")
    args = parser.parse_args()
    if args.training:
        download(URL, BASE / "bdd100k_seg_2018.zip", HASH)
    dest = ROOT / "data" / "drive.mp4"
    if not dest.exists():
        dest.parent.mkdir(exist_ok=True, parents=True)
        download(CLIP, BASE / "source.mp4")
        subprocess.run(
            [
                "ffmpeg",
                "-nostdin",
                "-v",
                "error",
                "-i",
                BASE / "source.mp4",
                "-map",
                "0:v:0",
                "-vf",
                "fps=15,scale=1280:720:flags=lanczos,setsar=1",
                "-an",
                "-pix_fmt",
                "yuv420p",
                "-c:v",
                "libx264",
                "-preset",
                "veryfast",
                "-crf",
                "17",
                "-movflags",
                "+faststart",
                "-threads",
                "5",
                "-n",
                dest,
            ],
            check=True,
        )
