"""Check the real dashboard in a separate headless Edge process. Only save public video views."""

from pathlib import Path
import json
import cv2
import requests
from playwright.sync_api import sync_playwright

root = Path(__file__).resolve().parents[1]
p = root / "output"


def health():
    response = requests.get("http://127.0.0.1:8114/health", timeout=5)
    response.raise_for_status()
    return response.json()


state = health()
assert not state["camera_active"]
results = {"model": state["model"]}


def check(label, ok):
    assert ok, label
    results[label] = True
    print(label, "passed", flush=True)
    (p / "ui-checks.json").write_text(json.dumps(results, indent=2))


with sync_playwright() as pw:
    b = pw.chromium.launch(headless=True, channel="msedge", args=["--mute-audio", "--disable-gpu"])
    page = b.new_page(viewport={"width": 1440, "height": 960})
    page.set_default_timeout(24000)
    errors = []
    page.on("pageerror", lambda e: errors.append(str(e)[:200]))
    page.goto("http://127.0.0.1:8514/")
    page.get_by_text("RoadSense", exact=True).first.wait_for()
    page.wait_for_timeout(1500)

    def click(label):
        page.get_by_text(label, exact=True).first.click()

    def wait(label):
        page.get_by_text(label, exact=False).first.wait_for(timeout=30000)

    def clean():
        assert not page.locator('[data-testid="stException"]').count(), page.locator(
            "body"
        ).inner_text()[-350:]
        assert not page.locator('[data-testid="stAlertContainer"]').count(), page.locator(
            "body"
        ).inner_text()[-350:]

    wait("STOP")
    clean()
    page.screenshot(path=str(p / "Five-signs.png"))
    for index, label in enumerate(
        ["STOP", "YIELD", "SPEED LIMIT", "NO ENTRY", "PEDESTRIAN CROSSING"], 1
    ):
        click(f"Scene {index}")
        wait(label)
        clean()
    check("five_sign_names", True)
    click("Pi 3 CPU")
    wait("Pi 3 CPU  ·")
    wait("PEDESTRIAN CROSSING")
    page.wait_for_timeout(500)
    clean()
    check("pi_sign", True)
    page.screenshot(path=str(p / "Five-signs-Pi.png"))
    click("A Drive video")
    wait("Comparison replay")
    page.wait_for_timeout(700)
    video = page.locator("video").first
    video.evaluate("(e)=>e.currentTime=11.8")
    video.evaluate("(e)=>e.play()")
    page.wait_for_timeout(3100)
    check("playback", video.evaluate("(e)=>e.currentTime>13 && e.duration>62 && e.duration<63"))
    clean()
    page.screenshot(path=str(p / "Dashboard.png"))
    video.evaluate("(e)=>e.pause()")
    click("Inspect a frame")
    wait("Regions in this frame")
    page.wait_for_timeout(700)
    clean()
    check("inspect", True)
    page.screenshot(path=str(p / "Inspect.png"))
    click("Clean source")
    page.wait_for_timeout(600)
    check("source", page.locator("video").first.evaluate("(e)=>e.duration>62 && e.duration<63"))
    click("Pi inference")
    wait("Run on Pi")
    click("Watch the recorded Pi run")
    page.wait_for_timeout(600)
    page.locator("video").first.evaluate("(e)=>e.play()")
    page.wait_for_timeout(1000)
    check("pi_recording", page.locator("video").first.evaluate("(e)=>e.currentTime>0 && e.duration>27"))
    page.locator("video").first.evaluate("(e)=>e.pause()")
    click("Watch the recorded Pi run")
    click("Run on Pi")
    wait("Pi 3 CPU  ·")
    page.wait_for_timeout(800)
    clean()
    check("pi_single_frame", True)
    page.screenshot(path=str(p / "Pi-inference.png"))
    click("B Live camera")
    wait("Start camera")
    with page.expect_popup() as event:
        page.get_by_text("Open clean video for a second screen", exact=True).click()
    screen = event.value
    screen.wait_for_function('document.querySelector("video")?.currentTime > .5')
    screen.get_by_text("Full screen", exact=True).click()
    screen.wait_for_function("document.fullscreenElement !== null")
    check("second_screen", screen.locator("video").evaluate("(e)=>e.loop && e.muted && !e.paused"))
    screen.close()
    click("Start camera")
    wait("Pi webcam frame")
    page.wait_for_timeout(1200)
    clean()
    check("camera", health()["camera_active"])
    click("Stop camera")
    wait("Start camera")
    check("camera_released", not health()["camera_active"])
    page.wait_for_timeout(1000)
    click("Replay from Pi")
    wait("Start replay")
    click("Pi 3 CPU")
    wait("Network input")
    click("Start replay")
    wait("Video from Pi frame")
    page.wait_for_timeout(2650)
    clean()
    check(
        "pi_stream",
        health()["camera_active"] and "Raspberry Pi 3 CPU" in page.locator("body").inner_text(),
    )
    page.screenshot(path=str(p / "Pi-stream.png"))
    click("Stop replay")
    wait("Start replay")
    click("Image upload")
    wait("Try a road scene")
    cap = cv2.VideoCapture(str(root / "data/drive.mp4"))
    ok, img = cap.read()
    cap.release()
    assert ok
    page.locator("input[type=file]").first.set_input_files(
        {"name": "drive.jpg", "mimeType": "image/jpeg", "buffer": cv2.imencode(".jpg", img)[1].tobytes()}
    )
    wait("Model prediction")
    page.wait_for_timeout(400)
    clean()
    check("image_upload", True)
    page.set_viewport_size({"width": 390, "height": 844})
    click("Five signs")
    page.wait_for_timeout(1200)
    clean()
    check("mobile_width", page.evaluate("document.documentElement.scrollWidth<=window.innerWidth"))
    page.screenshot(path=str(p / "Mobile.png"))
    b.close()
    if errors:
        raise RuntimeError(errors)
    check("completed", not health()["camera_active"])
