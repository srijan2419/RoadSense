"""Local-only model API and camera session owner."""

import base64
from contextlib import asynccontextmanager
import io
import os
from pathlib import Path
import secrets
import threading
import subprocess

import cv2
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import Response, FileResponse, HTMLResponse
import numpy as np
from PIL import Image, ImageOps
from starlette.concurrency import run_in_threadpool

from camera import Camera, pi_frame, CONFIG
from vision import ROOT, process
from perception import RoadModel
from pi.roadsigns import Tracks
import csv, time, json
from datetime import datetime, timezone

CHECKPOINT = Path(os.getenv("ROADSENSE_MODEL", ROOT / "models" / "scene_deeplabv3plus.pt"))
VIDEO = ROOT / "data" / "drive.mp4"
lock = threading.Lock()
session = {}


def release():
    if session:
        session["capture"].close()
        session.clear()


@asynccontextmanager
async def lifespan(app):
    app.state.net = RoadModel(CHECKPOINT)
    yield
    with lock:
        release()


app = FastAPI(title="RoadSense", version="1.0", lifespan=lifespan)


@app.middleware("http")
async def local_only(req: Request, call_next):
    # Browser pages from other origins cannot open the camera, even on localhost.
    if req.headers.get("host", "").split(":")[0] not in ("localhost", "127.0.0.1", "testserver"):
        return Response(status_code=403)
    if req.method == "POST" and req.headers.get("x-roadsense") != "1":
        return Response(status_code=403)
    res = await call_next(req)
    res.headers["cache-control"] = "no-store"
    return res


def jpeg(rgb):
    return cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 90])[
        1
    ].tobytes()


def snapshot(rgb, detail=False):
    net = app.state.net
    drawn, regions, ms = net.run(rgb, detail=detail) if hasattr(net, "run") else process(net, rgb)
    return dict(
        model=net.sha,
        device=net.device,
        inference_ms=round(ms, 1),
        original=base64.b64encode(jpeg(rgb)).decode(),
        overlay=base64.b64encode(jpeg(drawn)).decode(),
        regions=[r.public() for r in regions],
    )


@app.get("/health")
def health():
    net = app.state.net
    return dict(
        ready=True,
        scene=net.scene.sha,
        device=net.device,
        model=net.sha,
        ssh_config=CONFIG.is_file(),
        camera_active=bool(session and not session["capture"].done),
    )


@app.get("/source")
def source(signs: bool = False):
    if signs:
        return FileResponse(ROOT / "data/signs.mp4", media_type="video/mp4")
    if not VIDEO.exists():
        raise HTTPException(404, "Missing drive video")
    return FileResponse(VIDEO, media_type="video/mp4")


@app.get("/screen", response_class=HTMLResponse)
def screen(signs: bool = True):
    """A clean, looping source that stays open when the dashboard switches to the webcam."""
    return """<!doctype html><html lang="en"><meta charset="utf-8">
    <meta name="viewport" content="width=device-width,initial-scale=1">
    <title>RoadSense · Clean drive video</title>
    <style>body{background:black;margin:0}video{display:block;width:100vw;height:100vh;object-fit:contain}
    button{position:fixed;right:20px;top:18px;background:#58eabc;color:#0b1522;border:0;
       font:600 16px system-ui;border-radius:10px;padding:12px 18px;cursor:pointer}
    :fullscreen button{display:none}</style>
    <video src="/source" aria-label="Unannotated drive by German Korb on Pexels"
       autoplay muted loop playsinline controls></video>
    <button title="Move this window to the display facing the webcam">Full screen</button>
    <script>const v=document.querySelector("video");
    document.querySelector("button").onclick=async()=>{
      await v.requestFullscreen();
      await v.play();
    };</script></html>""".replace(
        'src="/source"', 'src="/source?signs=true"' if signs else 'src="/source"'
    ).replace(
        "Unannotated drive by German Korb on Pexels",
        "Mapillary sign test photos" if signs else "Unannotated drive by German Korb on Pexels",
    )


@app.post("/predict")
async def predict(req: Request, detail: bool = False):
    buf = bytearray()
    async for block in req.stream():
        if len(buf) + len(block) > 8 * 1024 * 1024:
            raise HTTPException(413, "Maximum upload is 8 MiB")
        buf.extend(block)
    try:
        with Image.open(io.BytesIO(buf)) as f:
            if f.format not in ("JPEG", "PNG") or f.width * f.height > 4096 * 2160 or min(f.size) < 32:
                raise ValueError("Unsupported size or format")
            f = ImageOps.exif_transpose(f)
            f.thumbnail((1920, 1080))
            rgb = np.array(f.convert("RGB"))
    except (OSError, ValueError, Image.DecompressionBombError):
        raise HTTPException(422, "Provide a valid JPEG or PNG with supported dimensions.")
    return await run_in_threadpool(snapshot, rgb, detail)


@app.post("/example")
def example(index: int):
    if not 1 <= index <= 5:
        raise HTTPException(422, "Select one of five road photos")
    with Image.open(ROOT / f"data/examples/scene-{index}.jpg") as im:
        return snapshot(np.array(im.convert("RGB")))


@app.post("/clip")
def clip(second: float = 14, detail: bool = False):
    if not 0 <= second <= 62.5:
        raise HTTPException(422, "Choose a time from 0 to 62.5 seconds")
    cap = cv2.VideoCapture(str(VIDEO))
    try:
        cap.set(cv2.CAP_PROP_POS_MSEC, second * 1000)
        ok, bgr = cap.read()
        if not ok:
            raise HTTPException(503, "Source video unavailable")
        return snapshot(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), detail=detail)
    finally:
        cap.release()


@app.post("/edge")
def edge(camera: bool = False, second: float = 14, width: int = 320, signs: bool = False):
    if width not in (256, 320, 416, 512) or not 0 <= second <= 62.5:
        raise HTTPException(422, "Invalid Pi input")
    with lock:
        if camera and session and not session["capture"].done:
            raise HTTPException(409, "Stop the live camera before using it on the Pi.")
        try:
            result = pi_frame(camera, second, width, signs)
        except (OSError, ValueError, RuntimeError, subprocess.TimeoutExpired):
            raise HTTPException(503, "Pi unavailable. Check SSH, deployed weights and webcam.")
        if result.get("model") != app.state.net.sha:
            raise HTTPException(409, "The Pi is running a different checkpoint.")
        return result


@app.post("/live/open")
def open_live(on_pi: bool = False, clip: bool = False, width: int = 256, signs: bool = False):
    if width not in (256, 320, 416, 512):
        raise HTTPException(422, "Invalid input size")
    with lock:
        if session and not session["capture"].done:
            raise HTTPException(409, "The webcam is already active in another view.")
        release()
        try:
            session.update(
                token=secrets.token_hex(16),
                capture=Camera(on_pi, clip, width, signs),
                tracker=Tracks(),
                opened=time.monotonic(),
                count=0,
                source="webcam" if not clip else "photos" if signs else "drive",
                started=datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f"),
                last=0,
            )
        except OSError:
            raise HTTPException(503, "SSH is unavailable on this machine.")
        return {"token": session["token"]}


@app.post("/live/{token}/close")
def close_live(token: str):
    with lock:
        if token == session.get("token"):
            release()
    return {"closed": True}


@app.post("/live/{token}/frame")
def next_frame(token: str):
    with lock:
        if session.get("token") != token:
            raise HTTPException(410, "Camera session closed")
        try:
            seq, rgb = session["capture"].next(session["last"])
        except (ValueError, RuntimeError) as e:
            release()
            raise HTTPException(503, str(e))
        session["last"] = seq
        if session["capture"].edge:
            if rgb["model"] != app.state.net.sha:
                release()
                raise HTTPException(409, "Pi checkpoint mismatch")
            encoded = base64.b64decode(rgb["jpeg"])
            rows = rgb["regions"]
            seq, ms = rgb["n"], rgb["ms"]
        else:
            drawn, detections, ms = app.state.net.run(rgb, session["tracker"], live=True)
            rows = [r.public() for r in detections]
            encoded = jpeg(drawn)
        if not session["count"]:
            session["first"] = time.monotonic()
        rate = session["count"] / max(0.001, time.monotonic() - session["first"])
        session["count"] += 1
        folder = ROOT / "output" / "sessions"
        folder.mkdir(exist_ok=True, parents=True)
        with (folder / (session["started"] + ".csv")).open("a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            if session["count"] == 1:
                writer.writerow(
                    [
                        "utc",
                        "source",
                        "device",
                        "frame",
                        "name",
                        "confidence",
                        "track",
                        "lead",
                        "x",
                        "y",
                        "w",
                        "h",
                        "inference_ms",
                        "processed_fps",
                        "detector_sha256",
                    ]
                )
            now = datetime.now(timezone.utc).isoformat()
            for r in rows or [{}]:
                writer.writerow(
                    [
                        now,
                        session["source"],
                        "Pi" if session["capture"].edge else app.state.net.device,
                        seq,
                        r.get("name", ""),
                        r.get("confidence", ""),
                        r.get("track", ""),
                        r.get("lead", ""),
                        *r.get("box", [""] * 4),
                        round(ms, 2),
                        round(rate, 2),
                        app.state.net.sha,
                    ]
                )
        signals = [r for r in rows if r["kind"] < 5 or r["lead"]]
        return Response(
            encoded,
            media_type="image/jpeg",
            headers={
                "X-Milliseconds": str(round(ms, 1)),
                "X-Sequence": str(seq),
                "X-Signs": str(sum(r["kind"] < 5 for r in signals)),
                "X-Lead": str(int(any(r["lead"] for r in signals))),
                "X-Labels": json.dumps([[r["name"], round(r["confidence"], 3)] for r in signals[:12]]),
            },
        )
