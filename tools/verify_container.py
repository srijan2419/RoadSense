"""Run a bounded, offline smoke test against the local Compose image. Preserve no camera input."""

from pathlib import Path
import subprocess, time, json

root = Path(__file__).resolve().parents[1]


def run(*args, timeout=50):
    return subprocess.check_output(["docker", *args], cwd=root, text=True, timeout=timeout).strip()


image = run("image", "inspect", "roadsense-roadsense", "--format", "{{.Id}}")
container = run("run", "--network", "none", "--cpus", "4", "--memory", "4g", "--detach", image)
try:
    for _ in range(100):
        status = run("inspect", "--format", "{{.State.Status}} {{.State.Health.Status}}", container)
        if status == "running healthy":
            break
        if status.startswith("exited"):
            raise RuntimeError("container exited")
        time.sleep(1)
    assert status == "running healthy", status
    code = """import requests,json
url='http://127.0.0.1:8114'
out=dict(api=requests.get(url+'/health',timeout=8).json(),streamlit=requests.get('http://127.0.0.1:8514/_stcore/health',timeout=8).text,examples=[])
for index,label in enumerate(('STOP','YIELD','SPEED LIMIT','NO ENTRY','PEDESTRIAN CROSSING'),1):
 r=requests.post(url+'/example',params=dict(index=index),headers={'X-RoadSense':'1'},timeout=45)
 r.raise_for_status()
 s=[q['name'] for q in r.json()['regions'] if q['kind']<5]
 assert label in s
 out['examples'].append(s)
print(json.dumps(out))"""
    data = json.loads(run("exec", container, "python", "-c", code, timeout=190))
    assert data["api"]["ready"] and data["streamlit"] == "ok" and data["api"]["device"] == "cpu"
    assert (
        data["api"]["model"] == json.loads((root / "models/detector/detector.json").read_text())["model"]
    )
    data.update(image=image, network="none", status=status)
    (root / "output/container-check.json").write_text(json.dumps(data, indent=2))
    print(data)
except Exception:
    print(run("logs", "--tail", "10", container))
    raise
finally:
    run("stop", "--time", "8", container)
    run("rm", container)
