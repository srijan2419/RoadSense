"""Start both local services, and stop only this launcher's own processes."""

from pathlib import Path
import os
import socket
import subprocess
import sys
import time
from urllib.request import urlopen
import webbrowser

ROOT = Path(__file__).resolve().parent
HEADLESS = "--headless" in sys.argv
WEB = "http://127.0.0.1:8514"
API = "http://127.0.0.1:8114"
os.chdir(ROOT)
os.environ.update(
    HF_HUB_OFFLINE="1", NO_ALBUMENTATIONS_UPDATE="1", STREAMLIT_BROWSER_GATHER_USAGE_STATS="false"
)


def online(url):
    try:
        with urlopen(url, timeout=1) as r:
            return r.status == 200
    except OSError:
        return False


def main():
    marker = ROOT / "output" / ".stop"
    if "--stop" in sys.argv:
        if online(API + "/health") and online(WEB + "/_stcore/health"):
            marker.touch()
            print("Stopping the RoadSense demo.")
        return
    if not (ROOT / "models/scene_deeplabv3plus.pt").is_file():
        raise SystemExit("The trained checkpoint is missing from models/.")
    if online(WEB + "/_stcore/health") and online(API + "/health"):
        print("Already running at", WEB)
        if not HEADLESS:
            webbrowser.open(WEB)
        return
    for port in (8114, 8514):
        with socket.socket() as sock:
            if sock.connect_ex(("127.0.0.1", port)) == 0:
                raise SystemExit(f"Port {port} is already in use. Close the previous instance.")
    processes = []
    marker.unlink(missing_ok=True)

    def start(args, url):
        proc = subprocess.Popen([sys.executable, "-B", "-m", *args])
        processes.append(proc)
        for _ in range(150):
            if proc.poll() is not None:
                raise SystemExit("Service exited during startup")
            if online(url):
                return
            time.sleep(0.4)
        raise SystemExit("Timed out waiting for the local service")

    try:
        print("Loading the RoadSense checkpoint...", flush=True)
        start(
            ["uvicorn", "api:app", "--host", "127.0.0.1", "--port", "8114", "--no-access-log"],
            API + "/health",
        )
        bind = os.getenv("ROADSENSE_UI_BIND", "127.0.0.1")
        start(
            [
                "streamlit",
                "run",
                "dashboard.py",
                f"--server.address={bind}",
                "--server.port=8514",
                "--server.headless=true",
                "--server.fileWatcherType=none",
                "--browser.gatherUsageStats=false",
            ],
            WEB + "/_stcore/health",
        )
        print(f"RoadSense ready at {WEB}  |  Ctrl+C to stop", flush=True)
        if not HEADLESS:
            webbrowser.open(WEB)
        while all(p.poll() is None for p in processes):
            if marker.exists():
                marker.unlink(missing_ok=True)
                break
            time.sleep(0.5)
    except KeyboardInterrupt:
        pass
    finally:
        for proc in reversed(processes):
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=4)
                except subprocess.TimeoutExpired:
                    proc.kill()


if __name__ == "__main__":
    main()
