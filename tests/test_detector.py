import json
import pathlib
import types

import numpy as np
import pytest
import torch

from voxjepa import detector
from voxjepa.detector import Detector, describe, extract_nouns, target_object


@pytest.mark.parametrize(
    "text, nouns",
    [
        ("pick up the red cup", ["red cup"]),
        ("Grab the bottle.", ["bottle"]),
        ("put the red cup in the blue bowl", ["red cup", "blue bowl"]),
        ("pick up the cup and put it next to the bottle", ["cup", "bottle"]),
        ("grab the water bottle", ["water bottle"]),
        ("push the two tennis balls", ["tennis ball"]),
        ("move the cup to the left side", ["cup"]),
        ("cup", ["cup"]),
        ("move it to the left", []),
        ("", []),
    ],
)
def test_extract_nouns(text, nouns):
    assert extract_nouns(text) == nouns


def test_target_object_is_the_first_noun():
    assert target_object("put the red cup in the blue bowl") == "red cup"
    assert target_object("stop") is None


class FakeYOLOE:
    """Returns fixed boxes; class 0 is whatever was prompted first."""

    def __init__(self, boxes):
        self.boxes, self.classes, self.frames = boxes, [], []
        self.model = types.SimpleNamespace(get_text_pe=self._embed)

    def _embed(self, classes, cache_clip_model=False):
        assert cache_clip_model  # otherwise ultralytics reloads the text encoder on every prompt
        return f"embeddings of {classes}"

    def set_classes(self, classes, embeddings):
        assert embeddings == f"embeddings of {classes}"
        self.classes.append(list(classes))

    def predict(self, frame, conf, device, verbose):
        self.frames.append(frame)
        xyxy, scores, cls = zip(*self.boxes) if self.boxes else ((), (), ())
        boxes = types.SimpleNamespace(
            xyxy=torch.tensor(xyxy).reshape(-1, 4), conf=torch.tensor(scores), cls=torch.tensor(cls)
        )
        return [types.SimpleNamespace(boxes=boxes)]


BOXES = [
    ([10, 10, 50, 50], 0.6, 0),  # target
    ([60, 10, 90, 40], 0.9, 1),  # the other noun scores higher but is not the target
    ([0, 0, 20, 20], 0.8, 0),  # best target box
]


def test_detect_returns_the_best_box_of_the_target_class():
    yolo = FakeYOLOE(BOXES)
    found = Detector(model=yolo).detect(np.zeros((4, 4, 3), np.uint8), "cup", 0.3, others=["bowl"])
    assert found == detector.Detection((0.0, 0.0, 20.0, 20.0), pytest.approx(0.8))
    assert yolo.classes == [["cup", "bowl"]]


def test_detect_respects_min_score_and_reuses_classes():
    yolo = FakeYOLOE(BOXES)
    finder = Detector(model=yolo)
    assert finder.detect(np.zeros((4, 4, 3), np.uint8), "cup", 0.85) is None
    finder.detect(np.zeros((4, 4, 3), np.uint8), "cup", 0.85)
    assert yolo.classes == [["cup"]]  # unchanged prompt: no re-embedding


def test_detect_hands_ultralytics_a_bgr_frame():
    yolo = FakeYOLOE([])
    frame = np.zeros((2, 2, 3), np.uint8)
    frame[..., 0] = 255  # pure red in RGB
    Detector(model=yolo).detect(frame, "cup")
    assert (yolo.frames[0][..., 2] == 255).all() and (yolo.frames[0][..., 0] == 0).all()


def test_describe_is_json_ready():
    out = describe(
        "put the red cup in the bowl", np.zeros((4, 4, 3), np.uint8), Detector(model=FakeYOLOE(BOXES))
    )
    assert json.loads(json.dumps(out)) == {
        "text": "put the red cup in the bowl",
        "nouns": ["red cup", "bowl"],
        "target": "red cup",
        "bbox": [0.0, 0.0, 20.0, 20.0],
        "score": 0.8,
    }


def test_describe_without_a_noun_skips_detection():
    yolo = FakeYOLOE(BOXES)
    out = describe("move it to the left", np.zeros((4, 4, 3), np.uint8), Detector(model=yolo))
    assert out["target"] is None and out["bbox"] is None and not yolo.frames


def test_save_start_image_writes_a_timestamped_jpeg(tmp_path):
    import cv2

    frame = np.zeros((8, 8, 3), np.uint8)
    frame[..., 0] = 255  # red in RGB
    first = detector.save_start_image(frame, tmp_path / "start img")
    second = detector.save_start_image(frame, tmp_path / "start img")
    assert first != second and first.suffix == ".jpg"
    saved = cv2.imread(str(first))  # BGR
    assert saved[..., 2].min() > 240 and saved[..., 0].max() < 15


def test_start_img_folder_is_next_to_the_program():
    assert detector.START_IMG_DIR == pathlib.Path(detector.__file__).parent / "start img"


def test_annotated_path_adds_a_suffix_to_the_name():
    image = pathlib.Path("start img/20261204_004815_338475.jpg")
    assert detector.annotated_path(image) == pathlib.Path("start img/20261204_004815_338475_annotated.jpg")


def test_save_annotated_image_draws_the_box_beside_the_original(tmp_path):
    import cv2

    frame = np.zeros((100, 100, 3), np.uint8)
    image = detector.save_start_image(frame, tmp_path)
    out = {"target": "cup", "bbox": [20.0, 40.0, 80.0, 90.0], "score": 0.8}
    path = detector.save_annotated_image(frame, out, image)
    assert path == tmp_path / f"{image.stem}_annotated.jpg"
    drawn = cv2.imread(str(path))
    assert drawn[65, 20, 1] > 150 and drawn[65, 50].max() < 30  # green edge, untouched inside
    assert frame.max() == 0  # the caller's frame is not drawn on
    assert cv2.imread(str(image)).max() < 30  # the original stays clean


def test_save_annotated_image_marks_a_miss(tmp_path):
    import cv2

    frame = np.zeros((60, 200, 3), np.uint8)
    path = detector.save_annotated_image(
        frame, {"target": "cup", "bbox": None, "score": None}, tmp_path / "a.jpg"
    )
    assert path.name == "a_annotated.jpg" and cv2.imread(str(path))[..., 2].max() > 150  # red text
