"""Compile the selected YOLOv8 detector. Keep box decoding identical across CPU and GPU."""

from pathlib import Path
import argparse, sys, os, json, subprocess, importlib.metadata as md
import numpy as np
import torch
from torch import nn
from ultralytics import YOLO

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pi.roadsigns import CLASSES, digest


class Output(nn.Module):
    def __init__(self, detect):
        super().__init__()
        self.cv2 = detect.cv2
        self.cv3 = detect.cv3
        self.i, self.f = detect.i, detect.f

    def forward(self, features):
        return tuple(torch.cat((self.cv2[i](x), self.cv3[i](x)), 1) for i, x in enumerate(features))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("weights", type=Path)
    p.add_argument("dest", type=Path)
    a = p.parse_args()
    a.dest = a.dest.resolve()
    a.weights = a.weights.resolve()
    torch.set_num_threads(3)
    net = YOLO(str(a.weights)).model.float().eval().fuse(verbose=False)
    assert list(net.names.values()) == list(CLASSES)
    net.model[-1] = Output(net.model[-1])
    a.dest.mkdir(parents=True, exist_ok=True)
    os.chdir(a.dest)
    with torch.no_grad():
        sample = torch.rand(1, 3, 256, 416)
        jit = torch.jit.trace(net, sample, strict=False, check_trace=False)
        jit.save("roadsigns.ts")
        for w, h in [(256, 160), (320, 192), (416, 256), (512, 320)]:
            im = np.random.default_rng(42).integers(0, 256, (h, w, 3), dtype=np.uint8)
            x = torch.tensor(im).permute(2, 0, 1).float()[None] / 255
            ref = net(x)
            for act, expected in zip(jit(x), ref):
                torch.testing.assert_close(act, expected, rtol=1e-4, atol=1e-4)
            np.savez(f"probe{w}", **{f"head{i}": t.numpy()[0, :, ::4, ::4] for i, t in enumerate(ref)})
    exe = next(
        f.locate().resolve()
        for f in md.distribution("pnnx").files
        if str(f).replace(chr(92), "/") in ("pnnx/pnnx.exe", "pnnx/pnnx")
    )
    with open("export.log", "w") as log:
        subprocess.run(
            [
                exe,
                "roadsigns.ts",
                "inputshape=[1,3,256,416]",
                "inputshape2=[1,3,192,320]",
                "fp16=1",
                "ncnnparam=detector.param",
                "ncnnbin=detector.bin",
            ],
            stdout=log,
            stderr=subprocess.STDOUT,
            check=True,
        )
    info = {
        "names": list(CLASSES),
        "checkpoint": digest(a.weights),
        "model": digest("roadsigns.ts"),
        "param": digest("detector.param"),
        "bin": digest("detector.bin"),
        "pnnx": md.version("pnnx"),
        "precision": "FP16 storage",
    }
    Path("detector.json").write_text(json.dumps(info, indent=2))
    print(info)
