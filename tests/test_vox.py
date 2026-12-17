import json

import numpy as np
from test_detector import BOXES, FakeYOLOE

from voxjepa import detector, vox


class FakeCamera:
    def __init__(self):
        self.calls = 0

    def frame(self):
        self.calls += 1
        return np.zeros((100, 100, 3), np.uint8)


def test_handle_detects_and_saves_both_images(tmp_path, monkeypatch):
    monkeypatch.setattr(detector, "START_IMG_DIR", tmp_path)
    monkeypatch.setattr(detector.save_start_image, "__defaults__", (tmp_path,))
    camera = FakeCamera()
    out = vox.handle("put the red cup in the bowl", camera, detector.Detector(model=FakeYOLOE(BOXES)), 0.3)
    assert camera.calls == 1
    assert out["target"] == "red cup" and out["bbox"] == [0.0, 0.0, 20.0, 20.0]
    image, annotated = map(__import__("pathlib").Path, (out["image"], out["annotated"]))
    assert image.parent == tmp_path and annotated.name == f"{image.stem}_annotated.jpg" and annotated.exists()
    json.dumps(out)


def test_handle_without_saving():
    out = vox.handle("grab the cup", FakeCamera(), detector.Detector(model=FakeYOLOE([])), 0.3, save=False)
    assert out["target"] == "cup" and out["bbox"] is None and "image" not in out


def test_summary_lines():
    found = {"text": "grab the cup", "target": "cup", "bbox": [10, 20, 30, 60], "score": 0.8}
    assert (
        vox.summary(found) == '"grab the cup" -> cup: found, score 0.80, box (10,20)-(30,60), centre (20, 40)'
    )
    assert vox.summary(found | {"bbox": None, "score": None}).endswith("cup: not found")
    assert vox.summary({"text": "stop", "target": None, "bbox": None}).endswith("no object named")
    assert vox.summary(found | {"annotated": "/x/1_annotated.jpg"}).endswith("saved 1_annotated.jpg")


def test_listener_passes_only_settings_stt_accepts(monkeypatch):
    calls = []
    monkeypatch.setattr(
        vox.stt, "listen", lambda device=None, language="en": calls.append((device, language)) or "hi"
    )
    listen = vox.listener({"device": 3, "language": "de", "backend": "alsa", "keywords": None}, typed=False)
    assert listen() == "hi" and calls == [(3, "de")]


def test_typed_listener_skips_blank_lines(monkeypatch):
    import io

    monkeypatch.setattr(vox.sys, "stdin", io.StringIO("\n  \npick up the cup\n"))
    assert vox.listener({}, typed=True)() == "pick up the cup"
