import io
from types import SimpleNamespace
import cv2
import numpy as np
from fastapi.testclient import TestClient

import api
from camera import jpegs
from vision import fit, objects, Tracker, Region, overlap, paint, META


def test_named_signs_and_lead_selection():
    from pi.roadsigns import CLASSES, choose_lead, Detection, Tracks

    assert CLASSES == ("STOP", "YIELD", "SPEED LIMIT", "NO ENTRY", "PEDESTRIAN CROSSING", "VEHICLE")
    vehicles = [
        Detection(5, (10, 190, 170, 135), 0.9),
        Detection(5, (261, 150, 88, 70), 0.82),
        Detection(5, (244, 200, 144, 112), 0.86),
    ]
    choose_lead(vehicles, (640, 360))
    assert [v.lead for v in vehicles] == [False, False, True]
    t = Tracks()
    assert not t.update([Detection(0, (6, 6, 22, 22), 0.55)])
    assert t.update([Detection(0, (8, 6, 22, 22), 0.59)])[0].track == 1
    assert t.update([Detection(1, (8, 6, 22, 22), 0.90)])[0].track == 2
    assert not t.update([])


def test_no_detection_on_empty_logits_and_class_assignment():
    from pi.roadsigns import decode

    heads = [np.full((70, h, w), -12, dtype=np.float32) for h, w in [(20, 32), (10, 16), (5, 8)]]
    assert decode(heads, (256, 160), (0, 0, 1)) == []
    heads[0][67, 10, 16] = 6
    r = decode(heads, (256, 160), (0, 0, 1))
    assert len(r) == 1 and r[0].name == "NO ENTRY" and r[0].confidence > 0.9


def test_notebook_label_contract():
    assert META["names"][6:8] == ["traffic light", "traffic sign"]
    assert META["classes"] == len(META["names"]) == 19
    assert META["eval_hw"] == [736, 1280]


def test_padding_is_bottom_right():
    image = np.zeros((360, 640, 3), np.uint8)
    padded, h, w = fit(image, (1280, 736))
    assert (h, w) == (720, 1280)
    assert padded.shape == (736, 1280, 3)
    assert np.all(padded[720:] == [123, 116, 103]) and not padded[0].any()


def test_small_object_threshold_and_masks():
    ids = np.zeros((60, 120), np.uint8)
    ids[10:14, 30:35] = 7
    ids[30:32, 30:35] = 6
    r = objects(ids, np.ones_like(ids, dtype=np.float32))
    assert len(r) == 1 and r[0].kind == 7 and r[0].box == (30, 10, 5, 4)
    img = np.zeros((*ids.shape, 3), np.uint8)
    assert paint(img, ids, r).shape == img.shape


def test_tracker_expires_and_does_not_merge_classes():
    t = Tracker()
    make = lambda k=7: Region(k, (40, 20, 30, 30), 0.8)
    assert t.update([make()]) == []
    assert t.update([make(), make(6)])[0].track == 1
    assert {r.track for r in t.update([make(), make(6)])} == {1, 2}
    for _ in range(5):
        t.update([])
    assert not t.tracks
    assert not t.update([make()])
    assert overlap((0, 0, 1, 1), (10, 10, 1, 1)) == 0


def test_api_rejects_invalid_input_without_model():
    c = TestClient(api.app)
    headers = {"x-roadsense": "1"}
    assert c.post("/predict", content=b"no").status_code == 403
    assert c.post("/predict", headers=headers, content=b"no").status_code == 422
    assert c.post("/clip?second=nan", headers=headers).status_code == 422
    assert c.post("/edge?width=100", headers=headers).status_code == 422
    assert c.post("/live/stale/frame", headers=headers).status_code == 410
    assert c.post("/live/open?width=0", headers=headers).status_code == 422
    assert c.post("/predict", headers=headers, content=b"x" * (8 * 1024 * 1024 + 1)).status_code == 413
    assert c.get("/health", headers={"host": "example.com"}).status_code == 403


def test_failed_camera_is_released(monkeypatch):
    class Offline:
        def __init__(self, *args):
            self.done = False

        def next(self, _):
            raise RuntimeError("No frames")

        def close(self):
            self.done = True

    monkeypatch.setattr(api, "Camera", Offline)
    monkeypatch.setattr(api, "session", {})
    c = TestClient(api.app)
    headers = {"x-roadsense": "1"}
    token = c.post("/live/open", headers=headers).json()["token"]
    old = api.session["capture"]
    assert c.post("/live/open", headers=headers).status_code == 409
    assert c.post(f"/live/{token}/frame", headers=headers).status_code == 503
    assert old.done and not api.session
    assert c.post("/live/open", headers=headers).status_code == 200


def test_mismatched_pi_checkpoint(monkeypatch):
    monkeypatch.setattr(api.app.state, "net", SimpleNamespace(sha="current"), raising=False)
    monkeypatch.setattr(api, "pi_frame", lambda *args: {"model": "old"})
    assert TestClient(api.app).post("/edge", headers={"X-RoadSense": "1"}).status_code == 409


def test_component_counts_match_notebook_thresholds():
    from tools.measure import component_counts, BINS

    counts = {
        META["names"][c]: dict(recall_by_size={key: [0, 0] for key, _, _ in BINS}, precision=[0, 0])
        for c in (6, 7)
    }
    truth = np.zeros((80, 80), np.uint8)
    pred = truth.copy()
    truth[20:30, 30:40] = 7
    pred[20:30, 35:45] = 7
    truth[50:55, 50:57] = 6
    pred[10:20, 20:30] = 6
    component_counts(counts, truth, pred)
    assert counts["traffic sign"]["recall_by_size"]["small 40-200 px"] == [1, 1]
    assert counts["traffic light"]["recall_by_size"]["small 40-200 px"] == [0, 0]
    assert counts["traffic sign"]["precision"] == [1, 1]
    assert counts["traffic light"]["precision"] == [0, 1]


def test_mjpeg_parser_with_partial_frames():
    a = b"\xff\xd8abc\xff\xd9"
    b = b"\xff\xd8def\xff\xd9"
    stream = io.BytesIO(b"?" * 65535 + a + b + b"\xff\xd8")
    assert list(jpegs(stream)) == [a, b]


def test_valid_image(monkeypatch):
    def predict(im, size):
        assert im.shape == (96, 160, 3)
        assert list(im[0, 0]) == [125, 10, 20]
        return np.full(im.shape[:2], 255, np.uint8), np.zeros(im.shape[:2], np.float32)

    fake = SimpleNamespace(sha="test", device="cpu", predict=predict)
    monkeypatch.setattr(api.app.state, "net", fake, raising=False)
    content = cv2.imencode(".png", np.full((96, 160, 3), (20, 10, 125), np.uint8))[1].tobytes()
    c = TestClient(api.app)
    res = c.post("/predict", headers={"X-RoadSense": "1"}, content=content)
    assert res.status_code == 200 and res.json()["regions"] == []
    assert res.json()["original"] == res.json()["overlay"]
