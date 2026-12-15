"""Check the NCNN detector on the paired Pi before installing its runtime files."""

import json, subprocess, sys, shutil, hashlib
from pathlib import Path

root = Path(__file__).resolve().parents[1]
b = Path(sys.argv[1]).resolve()
out = root / "output"
out.mkdir(exist_ok=True)
ssh = ["-F", str(Path.home() / ".ssh" / "roadsense_pi.conf")]


def run(cmd):
    return subprocess.check_output(["ssh", *ssh, "roadsense-pi", cmd], timeout=90, text=True)


def send(paths):
    subprocess.run(["scp", *ssh, *paths, "roadsense-pi:roadsense/yolo-stage/"], check=True, timeout=120)


run("mkdir -p ~/roadsense/yolo-stage ~/roadsense/demo")
names = [
    "detector.json",
    "detector.param",
    "detector.bin",
    *[f"probe{w}.npz" for w in (256, 320, 416, 512)],
]
send(
    [
        *[b / name for name in names],
        *[root / "pi" / n for n in ("edge.py", "roadsigns.py", "check_signs.py", "score_signs.py")],
    ]
)
subprocess.run(
    [
        "ffmpeg",
        "-nostdin",
        "-v",
        "error",
        "-y",
        "-i",
        root / "data" / "signs.mp4",
        "-vf",
        "scale=640:360:flags=lanczos",
        "-an",
        "-c:v",
        "libx264",
        "-crf",
        "15",
        "-threads",
        "3",
        "-preset",
        "veryfast",
        b / "signs.mp4",
    ],
    check=True,
)
send([b / "signs.mp4"])
prefix = "cd ~/roadsense/yolo-stage && export PYTHONPATH=../bench/runtime OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 && "
report = json.loads(run(prefix + "python3 check_signs.py"))
assert len(report["checks"]) == 4
info = json.loads((b / "detector.json").read_text())
assert info["model"] == report["model"]
with (b / "roadsigns.ts").open("rb") as f:
    assert hashlib.file_digest(f, "sha256").hexdigest() == info["model"]
run(
    prefix
    + "cp detector.param detector.bin detector.json roadsigns.py edge.py signs.mp4 check_signs.py score_signs.py probe*.npz ../demo/"
)
dest = root / "models" / "detector"
dest.mkdir(exist_ok=True)
for name in names:
    if (b / name).resolve() != (dest / name).resolve():
        shutil.copyfile(b / name, dest / name)
if (b / "roadsigns.ts").resolve() != (dest / "roadsigns.ts").resolve():
    shutil.copyfile(b / "roadsigns.ts", dest / "roadsigns.ts")
(out / "detector_deploy.json").write_text(json.dumps(report, indent=2))
print("Deployed", report["model"])
