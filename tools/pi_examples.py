"""Use the first annotated GTSDB frame for each of the five classes, with the detector on the Pi."""

from pathlib import Path
import json, subprocess, sys, zipfile
from tempfile import TemporaryDirectory


def edge(path):
    from PIL import Image
    import time, numpy as np
    from roadsigns import Native, letterbox, decode, choose_lead, tile_boxes, annotate

    net = Native(Path.cwd())

    def detect(im, wh, threshold):
        small, aff = letterbox(im, wh)
        return decode(net.heads(np.array(small)), im.size, aff, threshold)

    for fn in sorted(path.glob("*.ppm")):
        im = Image.open(fn).convert("RGB")
        t = time.monotonic()
        rows = choose_lead(tile_boxes(im, detect, 0.36), im.size)
        elapsed = time.monotonic() - t
        annotate(im, rows).save(fn.with_suffix(".jpg"), quality=94)
        print(
            json.dumps(
                dict(
                    file=fn.name,
                    model=net.info["model"],
                    seconds=elapsed,
                    regions=[r.public() for r in rows],
                )
            ),
            flush=True,
        )


def run():
    import secrets
    from gtsdb import archive

    root = Path(__file__).resolve().parents[1]
    target = root / "output" / "full_scenes"
    target.mkdir(exist_ok=True)
    examples = json.loads((root / "output/sign_tests/gtsdb640/raw.json").read_text())
    inputs = [next(item for item in examples if any(k == c for k, b in item["truth"])) for c in range(5)]
    ssh = ["-F", str(Path.home() / ".ssh" / "roadsense_pi.conf"), "-o", "BatchMode=yes"]
    remote = "full-" + secrets.token_hex(5)

    def console(cmd):
        return subprocess.check_output(["ssh", *ssh, "roadsense-pi", cmd], timeout=360, text=True)

    with TemporaryDirectory() as tmp, zipfile.ZipFile(archive) as z:
        files = []
        for i, entry in enumerate(inputs):
            f = Path(tmp) / f"frame{i + 1}.ppm"
            f.write_bytes(z.read("FullIJCNN2013/" + entry["source"]))
            files.append(f)
        console(f"mkdir -p ~/roadsense/eval/{remote}")
        subprocess.run(
            ["scp", *ssh, Path(__file__), *files, f"roadsense-pi:roadsense/eval/{remote}/"],
            check=True,
            timeout=90,
        )
        cmd = f"cd ~/roadsense/demo && PYTHONPATH=.:../bench/runtime OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 python3 ../eval/{remote}/pi_examples.py --edge"
        results = [json.loads(l) for l in console(cmd).splitlines()]
        assert [r["file"] for r in results] == [f.name for f in files]
        for item, example in zip(results, inputs):
            item.update(source=example["source"], truth=example["truth"])
            print(
                item["source"],
                round(item["seconds"], 2),
                [s["name"] for s in item["regions"] if s["kind"] < 5],
            )
        subprocess.run(
            ["scp", *ssh, f"roadsense-pi:roadsense/eval/{remote}/frame*.jpg", target],
            check=True,
            timeout=60,
        )
        (target / "pi_examples.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    if "--edge" in sys.argv:
        edge(Path(__file__).resolve().parent)
    else:
        run()
