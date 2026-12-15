"""Pin the original sign annotations and check every downloaded shard before training."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import hashlib, requests, time, os, argparse

ROOT = Path(os.environ.get("LOCALAPPDATA", Path.home() / ".cache")) / "RoadSense" / "signs"
ROOT.mkdir(exist_ok=True, parents=True)
MT = "ThankGod/mapillary_traffic_sign_dataset"
GT = "bazyl/GTSRB"
REV = {MT: "f60599bb4b49bb4e636047c5d47d2b4d88558264", GT: "a8093a9c7757b59d64702f892002542e8f3a1fb0"}


def fetch(dataset, names):
    meta = requests.get(
        f"https://huggingface.co/api/datasets/{dataset}/revision/{REV[dataset]}?blobs=true", timeout=20
    )
    meta.raise_for_status()
    entries = {i["rfilename"]: i for i in meta.json()["siblings"]}
    for name, short in names:
        entry = entries[name]
        size = entry["size"]
        url = f"https://huggingface.co/datasets/{dataset}/resolve/{REV[dataset]}/{name}"
        final = ROOT / short
        if final.exists() and final.stat().st_size == size:
            continue
        partial = final.with_suffix(".partial")
        t = time.monotonic()
        stride = 8 * 1024**2

        def part(a):
            b = min(a + stride, size) - 1
            for tries in range(5):
                try:
                    r = requests.get(url, headers={"Range": f"bytes={a}-{b}"}, timeout=(15, 60))
                    r.raise_for_status()
                    if len(r.content) != b - a + 1:
                        raise ValueError("Incomplete range")
                    with partial.open("r+b") as f:
                        f.seek(a)
                        f.write(r.content)
                    return
                except Exception:
                    if tries == 4:
                        raise
                    time.sleep(1 + tries)

        with partial.open("wb") as f:
            f.truncate(size)
        with ThreadPoolExecutor(10) as pool:
            list(pool.map(part, range(0, size, stride)))
        if "lfs" in entry:
            with partial.open("rb") as f:
                assert hashlib.file_digest(f, "sha256").hexdigest() == entry["lfs"]["sha256"]
        partial.replace(final)
        print(short, size, round(time.monotonic() - t, 2), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--train", type=int, default=8)
    p.add_argument("--val", type=int, default=2)
    args = p.parse_args()
    fetch(
        MT,
        [
            ("id2labels.txt", "labels.txt"),
            ("train_mtsd/train-00000-of-00045.parquet", "mt_train00.parquet"),
        ],
    )
    fetch(
        GT,
        [
            ("data/train-00000-of-00001-dc762c064c221993.parquet", "gt_train.parquet"),
            ("data/test-00000-of-00001-747a54d4a6461a97.parquet", "gt_test.parquet"),
        ],
    )
    fetch(
        MT,
        [(f"val_mtsd/val-{i:05d}-of-00007.parquet", f"mt_val{i:02d}.parquet") for i in range(args.val)],
    )
    fetch(
        MT,
        [
            (f"train_mtsd/train-{i:05d}-of-00045.parquet", f"mt_train{i:02d}.parquet")
            for i in range(1, args.train)
        ],
    )
