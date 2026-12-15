"""Check the model, media and test evidence before creating a local demonstration package."""

import argparse
import csv
import json
from hashlib import file_digest
from pathlib import Path
import shutil
import subprocess
from zipfile import ZipFile, ZIP_STORED, ZIP_DEFLATED

root = Path(__file__).resolve().parents[1]
out = root / "output"
parser = argparse.ArgumentParser()
parser.add_argument("run", type=Path)
parser.add_argument("build", type=Path)
args = parser.parse_args()


def sha(path):
    with path.open("rb") as f:
        return file_digest(f, "sha256").hexdigest()


def info(path):
    return json.loads(path.read_text())


def check_video(path, frames):
    raw = subprocess.check_output(
        [
            "ffprobe",
            "-v",
            "error",
            "-count_frames",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=codec_name,nb_read_frames,r_frame_rate,width,height",
            "-of",
            "json",
            path,
        ]
    )
    video = json.loads(raw)["streams"][0]
    assert int(video["nb_read_frames"]) == frames and video["codec_name"] == "h264"
    assert video["r_frame_rate"] == "15/1"
    print(path.name, video["width"], video["height"], frames, flush=True)


model = root / "models" / "scene_deeplabv3plus.pt"
fingerprint = sha(model)
assert sha(args.run / model.name) == fingerprint
assert info(root / "scene_meta.json") == info(args.run / "scene_meta.json")
notebook = "CaseStudy2_Traffic_Signs_Signals.ipynb"
assert sha(root / notebook) == info(args.run / "config.json")["notebook"]
assert len(info(args.run / "history.json")) == 6
assert (args.run / "stdout.log").read_text().strip().endswith("Training complete")
a = info(out / "replay.json")
b = info(out / "pi-replay.json")
deployment = info(out / "deployment.json")
checks = info(out / "checks.json")
ui = info(out / "ui-checks.json")
assert a["frames"] == 940 and b["outputs"] == len(b["updates"])
assert checks["completed"] and ui["completed"]
assert "passed" in (out / "unit-tests.txt").read_text(encoding="utf-8-sig")
assert all(
    k in checks
    for k in ("pi_webcam", "gpu_webcam", "native_clip", "native_camera", "pi_replay", "gpu_replay")
)
pixel = info(out / "test_pixels.json")
objects = info(out / "object_results.json")
assert pixel["count"] == 500 and objects["count"] + len(objects["excluded"]) == 500
assert pixel["split_sha256"] == sha(args.run / "split.json")
assert {
    a["model_sha256"],
    b["model_sha256"],
    deployment["export"]["checkpoint"],
    ui["model"],
    deployment["probe"]["model"],
    checks["health"]["model"],
    pixel["model_sha256"],
    objects["model_sha256"],
} == {fingerprint}
assert info(args.build / "edge.json") == deployment["export"]
for suffix in ("param", "bin"):
    assert sha(args.build / ("scene." + suffix)) == deployment["export"][suffix]
assert a["source_sha256"] == sha(root / "data/drive.mp4")
with (out / "frames.csv").open(newline="") as f:
    assert [int(r["frame"]) for r in csv.DictReader(f)] == list(range(940))
for name, report, count in [
    ("RoadSense-drive.mp4", a, 940),
    ("RoadSense-Pi.mp4", b, b["encoded_frames"]),
]:
    assert sha(out / name) == report["video_sha256"]
    check_video(out / name, count)
check_video(root / "data/drive.mp4", 940)

source_list = [
    ".dockerignore",
    ".gitattributes",
    ".gitignore",
    ".streamlit/config.toml",
    notebook,
    "Connect-RoadSense.cmd",
    "Run-RoadSense.cmd",
    "Stop-RoadSense.cmd",
    "Dockerfile",
    "README.md",
    "compose.yaml",
    "scene_meta.json",
    "requirements.txt",
    "requirements-training.txt",
    "api.py",
    "camera.py",
    "dashboard.py",
    "launch.py",
    "render.py",
    "vision.py",
    "pi/edge.py",
    "tests/test_pipeline.py",
    *[
        f"tools/{name}.py"
        for name in (
            "connect_pi",
            "deploy_pi",
            "export_pi",
            "fetch",
            "measure",
            "package_demo",
            "record_pi",
            "train",
            "verify",
            "verify_ui",
        )
    ],
]
files = [root / name for name in source_list] + [model, root / "data/drive.mp4"]
for directory, source, names in [
    (
        out / "training",
        args.run,
        [
            "config.json",
            "history.json",
            "split.json",
            "stdout.log",
            *[f"val_{i:02d}.npy" for i in range(1, 7)],
        ],
    ),
    (
        root / "models/pi",
        args.build,
        ["ref160.npz", "ref320.npz", "scene.param", "scene.bin", "edge.json"],
    ),
]:
    directory.mkdir(exist_ok=True, parents=True)
    for name in names:
        if (source / name).resolve() != (directory / name).resolve():
            shutil.copyfile(source / name, directory / name)
        files.append(directory / name)
files.extend(
    out / name
    for name in [
        "Dashboard.png",
        "Inspect.png",
        "Pi-stream.png",
        "Pi-inference.png",
        "Mobile.png",
        "pi-clip.jpg",
        "deployment.json",
        "checks.json",
        "ui-checks.json",
        "unit-tests.txt",
        "test_pixels.csv",
        "test_pixels.json",
        "object_results.json",
        "replay.json",
        "pi-replay.json",
        "detections.csv",
        "frames.csv",
        "RoadSense-drive.mp4",
        "RoadSense-Pi.mp4",
        *[f"frame-{i:04d}.jpg" for i in (12, 180, 345, 735, 825)],
    ]
)
manifest = out / "SHA256SUMS.txt"
manifest.write_text(
    "".join(f"{sha(path)}  {path.relative_to(root).as_posix()}\n" for path in files), encoding="ascii"
)
files.append(manifest)
partial = out / "RoadSense-demo.zip.partial"
with ZipFile(partial, "w") as bundle:
    for path in files:
        compression = (
            ZIP_STORED if path.suffix in {".mp4", ".jpg", ".png", ".bin", ".pt"} else ZIP_DEFLATED
        )
        bundle.write(path, "RoadSense/" + path.relative_to(root).as_posix(), compress_type=compression)
with ZipFile(partial) as bundle:
    assert len(bundle.namelist()) == len(files) and bundle.testzip() is None
partial.replace(out / "RoadSense-demo.zip")
print("Verified package", len(files), "files", fingerprint, flush=True)
