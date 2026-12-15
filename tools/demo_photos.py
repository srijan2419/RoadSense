"""Prepare a classroom input reel of real road photos, separate from training and scored splits."""

import json, hashlib, cv2, numpy as np, pyarrow.parquet as pq, subprocess, sys
from pathlib import Path
from collections import defaultdict
from sign_data import label, CLASSES, SITE, ROOT, decode
from map_signs import ids

OUT = Path(__file__).resolve().parents[1] / "data" / "examples"
OUT.mkdir(exist_ok=True, parents=True)


def main():
    mapping = json.loads((ROOT / "mapping.json").read_text())
    seen = {r["source"] for r in json.loads((SITE / "records.json").read_text())}
    f = pq.ParquetFile(ROOT / "mt_val02.parquet")
    names = ids(f)
    options = defaultdict(list)
    for r in f.read(columns=["image.path", "width", "height", "objects"]).to_pylist():
        filename = r["image"]["path"]
        if filename in seen:
            continue
        for c, box in zip(r["objects"]["category"], r["objects"]["bbox"]):
            k = label(mapping.get(str(names[c]), {}).get("label", ""))
            if k < 0:
                continue
            x, y, a, b = box
            if min(a - x, b - y) < 40 or x < 5 or y < 5 or a >= r["width"] - 5 or b >= r["height"] - 5:
                continue
            options[k].append((min(a - x, b - y), filename, box))
    cases = {}
    for i in range(5):
        for _, filename, box in sorted(options[i], reverse=True):
            if filename in cases:
                continue
            cases[filename] = (i, box)
            if sum(v[0] == i for v in cases.values()) == 5:
                break
    cards = defaultdict(list)
    for batch in f.iter_batches(24):
        for r in batch.to_pylist():
            filename = r["image"]["path"]
            if filename not in cases:
                continue
            i, box = cases[filename]
            image = decode(r["image"]["bytes"])
            h, w = image.shape[:2]
            x, y, a, b = box
            H = int(min(h, w * 9 / 16, max(b - y, a - x) * 4.2))
            W = round(H * 16 / 9)
            ox = int(np.clip((x + a) / 2 - W * 0.61, 0, w - W))
            oy = int(np.clip((y + b) / 2 - H * 0.44, 0, h - H))
            scene = cv2.resize(
                image[oy : oy + H, ox : ox + W], (1280, 720), interpolation=cv2.INTER_LANCZOS4
            )
            meta = dict(
                source=filename,
                target=CLASSES[i],
                source_crop=[ox, oy, W, H],
                box=[
                    round((x - ox) * 1280 / W),
                    round((y - oy) * 720 / H),
                    round((a - x) * 1280 / W),
                    round((b - y) * 720 / H),
                ],
            )
            cards[i].append((scene, meta))
    if "--inspect" in sys.argv:
        board = np.zeros((855, 1520, 3), np.uint8)
        for i in range(5):
            for j, (img, _) in enumerate(cards[i]):
                board[i * 171 : (i + 1) * 171, j * 304 : (j + 1) * 304] = cv2.resize(img, (304, 171))
        cv2.imwrite(str(ROOT / "contact.jpg"), board)
        return
    selected = [int(n) for n in sys.argv[1:]] or [0] * 5
    report = []
    ff = subprocess.Popen(
        [
            "ffmpeg",
            "-nostdin",
            "-y",
            "-v",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "bgr24",
            "-s",
            "1280x720",
            "-r",
            "10",
            "-i",
            "-",
            "-an",
            "-pix_fmt",
            "yuv420p",
            "-c:v",
            "libx264",
            "-crf",
            "15",
            "-preset",
            "veryfast",
            "-threads",
            "4",
            "-movflags",
            "+faststart",
            str(OUT.parent / "signs.mp4"),
        ],
        stdin=subprocess.PIPE,
    )
    for i, n in enumerate(selected):
        im, meta = cards[i][n]
        path = OUT / f"scene-{i + 1}.jpg"
        cv2.imwrite(str(path), im, [cv2.IMWRITE_JPEG_QUALITY, 97])
        report.append(dict(file=path.name, **meta, sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
        for _ in range(60):
            ff.stdin.write(memoryview(im))
    ff.stdin.close()
    assert ff.wait() == 0
    (OUT / "sources.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
