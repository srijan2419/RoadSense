"""Fine-tune compact detectors. Use only the training images for auxiliary vehicle labels."""

import argparse, os, time, hashlib, requests
from fetch_signs import ROOT

os.chdir(ROOT)
os.environ.update(
    YOLO_CONFIG_DIR=str(ROOT / "settings"),
    YOLO_OFFLINE="True",
    WANDB_MODE="disabled",
    NO_ALBUMENTATIONS_UPDATE="1",
    OMP_NUM_THREADS="3",
    MKL_NUM_THREADS="3",
)
import cv2, torch
from ultralytics import YOLO
from ultralytics.utils import SETTINGS

SITE = ROOT / "scenes"
cv2.setNumThreads(1)
torch.set_num_threads(3)


def checksum(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def sources():
    for name, sha in [
        ("yolov8n", "f59b3d833e2ff32e194b5bb8e08d211dc7c5bdf144b90d2c8412c47ccfc83b36"),
        ("yolo11n", "0ebbc80d4a7680d14987a577cd21342b65ecfd94632bd9a8da63ae6417644ee1"),
    ]:
        path = ROOT / (name + ".pt")
        if not path.exists():
            resp = requests.get(
                "https://github.com/ultralytics/assets/releases/download/v8.3.0/" + name + ".pt",
                timeout=60,
            )
            resp.raise_for_status()
            path.write_bytes(resp.content)
        if checksum(path) != sha:
            raise RuntimeError("Check source weights")


def vehicles():
    teacher = YOLO("yolov8n.pt")
    photos = sorted((SITE / "images" / "train").glob("mt_*.jpg"))
    count = 0
    for i in range(0, len(photos), 32):
        batch = photos[i : i + 32]
        results = teacher.predict(
            [cv2.imread(str(f)) for f in batch],
            device=0,
            imgsz=448,
            conf=0.4,
            iou=0.52,
            half=True,
            classes=[2, 5, 7],
            agnostic_nms=True,
            verbose=False,
        )
        for path, r in zip(batch, results):
            dest = SITE / "labels" / "train" / (path.stem + ".txt")
            lines = [s for s in dest.read_text().splitlines() if not s.startswith("5 ")]
            for x, y, w, h in r.boxes.xywhn.cpu().tolist():
                if min(w, h) < 0.022:
                    continue
                lines.append(f"5 {x:.7f} {y:.7f} {w:.7f} {h:.7f}")
                count += 1
            dest.write_text("\n".join(lines))
    print("Vehicle training labels from COCO model", count, flush=True)
    (SITE / "labels" / "train.cache").unlink(missing_ok=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", default="rs8")
    parser.add_argument("--model", choices=["yolov8n", "yolo11n"], default="yolov8n")
    parser.add_argument("--epochs", type=int, default=18)
    parser.add_argument("--size", type=int, default=448)
    parser.add_argument("--batch", type=int, default=48)
    parser.add_argument("--teacher", action="store_true")
    args = parser.parse_args()
    SETTINGS.update(
        {
            k: False
            for k in [
                "comet",
                "dvc",
                "hub",
                "mlflow",
                "neptune",
                "raytune",
                "tensorboard",
                "wandb",
                "clearml",
            ]
            if k in SETTINGS
        }
    )
    sources()
    if args.teacher:
        vehicles()
        torch.cuda.empty_cache()
    training = YOLO(args.model + ".pt")
    start = time.monotonic()

    def record(t):
        with (ROOT / (args.name + "-progress.log")).open("a") as f:
            print(t.epoch + 1, t.epochs, round(time.monotonic() - start, 2), file=f)

    training.add_callback("on_fit_epoch_end", record)
    training.train(
        data=str(SITE / "roads.yaml"),
        project=str(ROOT / "runs"),
        name=args.name,
        epochs=args.epochs,
        imgsz=args.size,
        device=0,
        batch=args.batch,
        workers=0,
        amp=True,
        cache="ram",
        seed=42,
        plots=False,
        deterministic=False,
        optimizer="AdamW",
        lr0=0.0015,
        lrf=0.08,
        cos_lr=True,
        warmup_epochs=1.5,
        patience=args.epochs,
        fliplr=0,
        mosaic=0.32,
        close_mosaic=4,
        scale=0.35,
        degrees=6,
        translate=0.14,
        perspective=0.0002,
        hsv_h=0.014,
        hsv_s=0.48,
        hsv_v=0.42,
        save=True,
        verbose=False,
        save_period=5,
    )
    print("Training complete", training.trainer.best, flush=True)
