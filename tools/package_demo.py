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


def check_video(path, frames, rate="15/1"):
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
    assert video["r_frame_rate"] == rate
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
    a["scene_sha256"],
    checks["health"]["scene"],
    deployment["export"]["checkpoint"],
    deployment["probe"]["model"],
    pixel["model_sha256"],
    objects["model_sha256"],
} == {fingerprint}
detector = root / "models/detector"
deploy = info(out / "detector_deploy.json")
meta = info(detector / "detector.json")
identity = sha(detector / "roadsigns.ts")
assert {
    a["model_sha256"],
    b["model_sha256"],
    ui["model"],
    checks["health"]["model"],
    deploy["model"],
    meta["model"],
} == {identity}
assert len(deploy["checks"]) == 4 and all(max(c["relative_mean_error"]) < 0.01 for c in deploy["checks"])
assert meta["checkpoint"] == sha(detector / "roadsense-yolov8n.pt")
comparison = sha(detector / "comparison-yolo11n.pt")
for suffix in ("param", "bin"):
    assert sha(detector / ("detector." + suffix)) == meta[suffix]
labels = ["STOP", "YIELD", "SPEED LIMIT", "NO ENTRY", "PEDESTRIAN CROSSING"]
assert meta["names"] == labels + ["VEHICLE"] and ui["five_sign_names"] and ui["pi_sign"]
photos = info(root / "data/examples/sources.json")
assert [p["target"] for p in photos] == labels
for j, p in enumerate(photos, 1):
    assert p["file"] == f"scene-{j}.jpg" and sha(root / "data/examples" / p["file"]) == p["sha256"]
for device in ("pi", "laptop"):
    results = checks["photos_" + device]
    assert [item["expected"] for item in results] == labels
    for item in results:
        assert any(
            r["name"] == item["expected"] and 0.36 <= r["confidence"] <= 1 for r in item["regions"]
        )
for i, label in enumerate(labels):
    assert any(
        any(r["name"] == label for r in u["regions"])
        for u in b["updates"]
        if 60 * i + 5 <= u["n"] <= 60 * i + 55
    )
eval_files = []
for k in ("pi320", "v8_960", "v11_960", "v8_tiles", "gtsdb416", "gtsdb640", "gtsdb_tiles"):
    d = out / "sign_tests" / k
    conf = info(d / "settings.json")
    assert conf["images"] == len(info(d / "raw.json")) == (900 if k.startswith("gtsdb") else 313)
    if k.startswith("gtsdb"):
        assert conf["model"] == identity
    else:
        assert conf["weights"] == (comparison if k == "v11_960" else meta["checkpoint"])
    with (d / "detection.csv").open(newline="") as table:
        assert [item["class"] for item in csv.DictReader(table)] == labels + ["macro"]
    eval_files.extend(
        d / name
        for name in ("detection.csv", "confusion.csv", "subsets.csv", "raw.json", "settings.json")
    )
for n in ("rs8", "rs11"):
    with (out / "sign_training" / (n + ".csv")).open() as table:
        assert len(list(csv.DictReader(table))) == 18
check_video(root / "data/signs.mp4", 300, "10/1")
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
    "perception.py",
    "pi/edge.py",
    "pi/roadsigns.py",
    "pi/score_signs.py",
    "pi/check_signs.py",
    "pi/scene_backend.py",
    "data/signs.mp4",
    "data/examples/sources.json",
    *[f"data/examples/scene-{j}.jpg" for j in range(1, 6)],
    "tests/test_pipeline.py",
    *[
        f"tools/{name}.py"
        for name in (
            "demo_photos",
            "export_signs",
            "fetch_signs",
            "install_signs",
            "map_signs",
            "sign_data",
            "train_signs",
            "gtsdb",
            "pi_examples",
            "verify_container",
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
files.extend(eval_files)
files.extend(
    detector / n
    for n in (
        "comparison-yolo11n.pt",
        "detector.bin",
        "detector.json",
        "detector.param",
        "roadsense-yolov8n.pt",
        "roadsigns.ts",
        *[f"probe{j}.npz" for j in (256, 320, 416, 512)],
    )
)
files.extend(
    out / "sign_training" / n
    for n in ("records.json", "mapping.json", "rs11.csv", "rs11.yaml", "rs8.csv", "rs8.yaml")
)
files.extend(
    out / n
    for n in (
        "RoadSense-report.docx",
        "RoadSense-presentation.pptx",
        "detector_deploy.json",
        "Five-signs.png",
        "Five-signs-Pi.png",
        *[f"Pi-sign-{i}.jpg" for i in range(1, 6)],
    )
)
assert len(files) == len(set(files))
assert all(p.is_file() and p.resolve().is_relative_to(root) for p in files)
container = info(out / "container-check.json")
assert container["status"] == "running healthy" and container["api"]["model"] == identity
assert len(container["examples"]) == 5 and all(
    n in found for n, found in zip(labels, container["examples"])
)
examples = info(out / "full_scenes/pi_examples.json")
assert len(examples) == 5
for i, item in enumerate(examples):
    assert item["model"] == identity and any(k == i for k, box in item["truth"])
    assert any(r["name"] == labels[i] for r in item["regions"])
files.extend(
    [
        out / "full_scenes/pi_examples.json",
        out / "container-check.json",
        out / "RoadSense-report.pdf",
        *[out / f"full_scenes/frame{i}.jpg" for i in range(1, 6)],
    ]
)
assert len(files) == len(set(files))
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
