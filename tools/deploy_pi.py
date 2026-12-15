"""Deploy the checkpoint and its reference arrays to the already paired RoadSense Pi."""

import argparse
from pathlib import Path
import subprocess
import sys
import json
from hashlib import file_digest

root = Path(__file__).resolve().parents[1]
ssh = Path.home() / ".ssh" / "roadsense_pi.conf"
parser = argparse.ArgumentParser()
parser.add_argument("build", type=Path)
parser.add_argument("--reuse", action="store_true", help="Use the release's existing NCNN export")
parser.add_argument(
    "--prepare", action="store_true", help="Also install NCNN and upload the downscaled source"
)
args = parser.parse_args()
build = args.build.resolve()
build.mkdir(exist_ok=True, parents=True)
(root / "output").mkdir(exist_ok=True)


def remote(command, capture=False):
    res = subprocess.run(
        ["ssh", "-F", ssh, "-T", "roadsense-pi", command],
        check=True,
        stdout=subprocess.PIPE if capture else None,
        text=True,
        timeout=120,
    )
    return res.stdout


def send(files, folder):
    subprocess.run(
        ["scp", "-F", ssh, *files, f"roadsense-pi:roadsense/{folder}/"], check=True, timeout=240
    )


model = root / "models" / "scene_deeplabv3plus.pt"
if args.reuse:
    info = json.loads((build / "edge.json").read_text())
    for path, key in (
        (model, "checkpoint"),
        (build / "scene.param", "param"),
        (build / "scene.bin", "bin"),
    ):
        with path.open("rb") as f:
            if file_digest(f, "sha256").hexdigest() != info[key]:
                raise ValueError(f"Incompatible export: {path.name}")
else:
    subprocess.run([sys.executable, root / "tools" / "export_pi.py", model, build], check=True)
remote("mkdir -p ~/roadsense/demo ~/roadsense/bench ~/roadsense/staging")
if args.prepare:
    subprocess.run(
        [
            sys.executable,
            "-m",
            "pip",
            "download",
            "--no-deps",
            "--platform",
            "manylinux_2_31_armv7l",
            "--only-binary=:all:",
            "--python-version",
            "311",
            "--abi",
            "cp311",
            "-d",
            build,
            "ncnn==1.0.20260526",
        ],
        check=True,
    )
    wheel = next(build.glob("ncnn-1.0.20260526-cp311-cp311-manylinux_2_31_armv7l.whl"))
    send([wheel], "bench")
    remote(
        "cd ~/roadsense/bench && python3 -m pip install --no-index --no-deps --target ./runtime ./"
        + wheel.name
    )
    subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            "-y",
            "-i",
            root / "data" / "drive.mp4",
            "-vf",
            "scale=640:360:flags=lanczos",
            "-an",
            "-c:v",
            "libx264",
            "-crf",
            "16",
            "-threads",
            "4",
            "-pix_fmt",
            "yuv420p",
            "-preset",
            "veryfast",
            "-movflags",
            "+faststart",
            build / "sample.mp4",
        ],
        check=True,
    )
    send([build / "sample.mp4"], "demo")
files = ["scene.param", "scene.bin", "edge.json", "ref160.npz", "ref320.npz"]
send([*(build / n for n in files), root / "pi" / "scene_backend.py"], "staging")
prefix = "export PYTHONPATH=../bench/runtime OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 && "
check = json.loads(
    remote("cd ~/roadsense/staging && " + prefix + "python3 scene_backend.py --verify", True)
)
assert len(check) == 2 and all(v["finite"] for v in check)
remote(
    "cd ~/roadsense/staging && cp scene.param scene.bin edge.json ref160.npz ref320.npz scene_backend.py ../demo/"
)
result = json.loads(
    remote("cd ~/roadsense/demo && " + prefix + "python3 scene_backend.py --second 17", True)
)
with model.open("rb") as f:
    assert result["model"] == file_digest(f, "sha256").hexdigest()
subprocess.run(
    ["scp", "-F", ssh, "roadsense-pi:roadsense/demo/overlay.jpg", root / "output" / "pi-clip.jpg"],
    check=True,
)
report = dict(parity=check, probe=result, export=json.loads((build / "edge.json").read_text()))
(root / "output" / "deployment.json").write_text(json.dumps(report, indent=2))
print("Deployed", result["model"], flush=True)
