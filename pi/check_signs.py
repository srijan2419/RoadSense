"""Verify the actual NCNN outputs against sampled logits from the selected model."""

from pathlib import Path
import time, json, numpy as np
from roadsigns import Native

root = Path(__file__).resolve().parent
net = Native(root)
report = []
for w, h in [(256, 160), (320, 192), (416, 256), (512, 320)]:
    im = np.random.default_rng(42).integers(0, 256, (h, w, 3), dtype=np.uint8)
    refs = np.load(root / f"probe{w}.npz")
    heads = net.heads(im)
    err = []
    for i, head in enumerate(heads):
        ref = refs[f"head{i}"]
        assert np.isfinite(head).all()
        err.append(float(np.mean(np.abs(head[:, ::4, ::4] - ref)) / max(0.001, np.mean(np.abs(ref)))))
    assert max(err) < 0.03, err
    t = time.monotonic()
    for _ in range(3):
        net.heads(im)
    report.append(
        dict(input_wh=[w, h], relative_mean_error=err, mean_ms=(time.monotonic() - t) * 1000 / 3)
    )
print(json.dumps(dict(model=net.info["model"], checks=report)))
