"""Recover the real category map by matching original MTSD coordinates, independent of category order."""

import json, time, requests
from pathlib import Path
from collections import defaultdict, Counter
from concurrent.futures import ThreadPoolExecutor
import pyarrow.parquet as pq
from fetch_signs import ROOT

ANNO = "https://huggingface.co/datasets/NgTMDuc/cl_dataset/raw/5646752f202ff960d82680bdfa430c656cbf0a1b/MTSD/annotations/mtsd_v2_fully_annotated/annotations/"
CACHE = ROOT / "annotations"
CACHE.mkdir(exist_ok=True)


def ids(f):
    names = json.loads(f.schema_arrow.metadata[b"huggingface"])["info"]["features"]["objects"][
        "feature"
    ]["category"]["names"]
    return [int(t.split("_")[1]) for t in names]


def get(key):
    path = CACHE / (key + ".json")
    if not path.exists():
        for _ in range(3):
            try:
                res = requests.get(ANNO + key + ".json", timeout=14)
                if res.status_code == 404:
                    return []
                if res.status_code == 429:
                    time.sleep(10)
                res.raise_for_status()
                res.json()
                path.write_bytes(res.content)
                break
            except Exception:
                time.sleep(1)
    if not path.exists():
        return []
    return json.loads(path.read_bytes())["objects"]


def lookup(k):
    rows = byimage[k]
    found = []
    for obj in get(k):
        b = obj["bbox"]
        for idx, coords in rows:
            if max(abs(b[a] - v) for a, v in zip(["xmin", "ymin", "xmax", "ymax"], coords)) < 0.2:
                found.append((idx, obj["label"], k))
    return found


if __name__ == "__main__":
    byimage = {}
    counts = Counter()
    for path in sorted(ROOT.glob("mt_*.parquet")):
        f = pq.ParquetFile(path)
        names = ids(f)
        for b in f.iter_batches(500, columns=["image.path", "objects"]):
            for row in b.to_pylist():
                k = Path(row["image"]["path"]).stem
                objs = row["objects"]
                byimage[k] = [(names[c], box) for c, box in zip(objs["category"], objs["bbox"])]
                counts.update(c for c, _ in byimage[k])
    catalog = ROOT / "catalog.json"
    if not catalog.exists():
        api = (
            ANNO.replace("co/datasets", "co/api/datasets").replace("/raw/", "/tree/").rstrip("/")
            + "?limit=1000"
        )
        keys = []
        while api:
            reply = requests.get(api, timeout=30)
            reply.raise_for_status()
            keys.extend(Path(t["path"]).stem for t in reply.json())
            api = reply.links.get("next", {}).get("url")
        catalog.write_text(json.dumps(keys))
    available = set(json.loads(catalog.read_text()))
    byimage = {k: v for k, v in byimage.items() if k in available}
    result = defaultdict(dict)
    ordered = sorted(byimage, key=lambda k: -len(set(t[0] for t in byimage[k])))
    for k in ordered:
        if (CACHE / (k + ".json")).exists():
            for idx, label, key in lookup(k):
                result[idx][key] = label
    for threshold, minimum in [(1, 1), (2, 8)]:
        planned = Counter()
        targets = []
        for k in ordered:
            if (CACHE / (k + ".json")).exists():
                continue
            rows = set(t[0] for t in byimage[k])
            if any(counts[i] >= minimum and planned[i] + len(result[i]) < threshold for i in rows):
                targets.append(k)
                planned.update(rows)
        print(len(targets), "source checks", flush=True)
        with ThreadPoolExecutor(5) as pool:
            for n, items in enumerate(pool.map(lookup, targets)):
                for idx, label, k in items:
                    result[idx][k] = label
                if n % 25 == 0:
                    print(n, len([i for i, r in result.items() if r]), flush=True)
        conflict = {i: r for i, r in result.items() if len(set(r.values())) > 1}
        print("conflicts", len(conflict), str(conflict)[:250])
        data = {
            i: dict(label=next(iter(r.values())), evidence=list(r))
            for i, r in result.items()
            if r and i not in conflict
        }
        (ROOT / "mapping.json").write_text(json.dumps(data, indent=1))
        print(len(data), "categories checked", sum(counts[c] for c in data), sum(counts.values()))
