"""Compile the local checkpoint as a single-frame NCNN graph for ARM."""

from pathlib import Path
import argparse
import hashlib
import importlib.metadata as md
import json
import os
import re
import subprocess
import numpy as np
import torch
import segmentation_models_pytorch as smp

parser = argparse.ArgumentParser()
parser.add_argument("checkpoint", type=Path)
parser.add_argument("output", type=Path)
args = parser.parse_args()
root = Path(__file__).resolve().parents[1]
metadata = json.loads((root / "scene_meta.json").read_text())
dest = args.output.resolve()
dest.mkdir(parents=True, exist_ok=True)


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


fingerprint = sha(args.checkpoint)
torch.set_num_threads(3)
net = smp.DeepLabV3Plus(metadata["encoder"], encoder_weights=None, classes=metadata["classes"])
net.load_state_dict(torch.load(args.checkpoint, map_location="cpu", weights_only=True))
net.eval()
os.chdir(dest)
with torch.inference_mode():
    for h, w in [(96, 160), (192, 320)]:
        x = torch.linspace(-1, 1, 3 * h * w).reshape(1, 3, h, w)
        y = net(x)
        assert torch.isfinite(y).all()
        np.savez(f"ref{w}", scores=y[0, :, ::8, ::8].numpy())
    traced = torch.jit.trace(net, x, strict=False, check_trace=False)
    traced.save("source.pt")
exe = next(
    f.locate().resolve()
    for f in md.distribution("pnnx").files
    if str(f).replace(chr(92), "/") in ("pnnx/pnnx.exe", "pnnx/pnnx")
)
with open("export.log", "w") as log:
    subprocess.run(
        [
            exe,
            "source.pt",
            "inputshape=[1,3,192,320]",
            "inputshape2=[1,3,96,160]",
            "fp16=1",
            "ncnnparam=scene.param",
            "ncnnbin=scene.bin",
        ],
        stdout=log,
        stderr=subprocess.STDOUT,
        check=True,
    )
graph = Path("scene.param").read_text()
# Fixed batch of one. Broadcast the globally pooled value to avoid invalid 1x1 bilinear reads.
shape = '12=0 13=0 6="1,1,//(256,0n),0n"'
if graph.count(shape) != 1:
    raise ValueError("Check pnnx version and review the global pooling reshape")
graph = graph.replace(shape, "0=1 1=1 2=256")
graph, n = re.subn(r"(?m)^(Interp\s+\S+\s+2 1 \d+ \d+ \d+ )0=2 5=1 6=0", r"\g<1>0=1 5=1 6=0", graph)
if n != 1:
    raise ValueError("Expected one pooling interpolation branch")
Path("scene.param").write_text(graph)
info = {
    "checkpoint": fingerprint,
    "param": sha(Path("scene.param")),
    "bin": sha(Path("scene.bin")),
    "pnnx": md.version("pnnx"),
    "classes": metadata["names"],
}
Path("edge.json").write_text(json.dumps(info, indent=2))
print("ARM export", fingerprint)
