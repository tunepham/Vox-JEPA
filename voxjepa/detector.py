"""Box 2: spoken command -> target noun -> bounding box, with YOLOE-v8-L (THU-MIG/yoloe).

The command text comes from ``voxjepa.stt``. Its noun phrases ("red cup", "bottle") are pulled
out with spaCy, the first one becomes the target, and YOLOE, an open-vocabulary detector,
looks for it in the camera frame.

Run it on its own with text piped from stt, typed with --text, or (with neither) by listening on
the microphone itself. Each command prints one JSON line on stdout:

    python -m voxjepa.stt | python -m voxjepa.detector
    python -m voxjepa.detector --text "pick up the red cup"

Every frame grabbed from the camera is saved to ``voxjepa/start img/`` (next to this file), together
with a copy showing the detection, e.g. ``20261204_004815_338475.jpg`` and
``20261204_004815_338475_annotated.jpg``. The JSON line names both in "image" and "annotated".
"""

import argparse
import contextlib
import datetime
import functools
import json
import pathlib
import sys
import time
from typing import NamedTuple

import numpy as np

BBox = tuple[float, float, float, float]  # x0, y0, x1, y1 in pixels

START_IMG_DIR = pathlib.Path(__file__).parent / "start img"  # captured camera frames
WEIGHTS = "checkpoints/yoloe-v8l-seg.pt"
DARK = 40  # mean pixel value below which a frame is too dark to detect much in  # YOLOE built on YOLOv8-L; downloaded on first use
SPACY_MODEL = "en_core_web_sm"

# Nouns that name a place or direction rather than an object: "on the left side", "at the top".
NOT_OBJECTS = {
    "left", "right", "top", "bottom", "front", "back", "middle", "center", "centre", "side", "edge",
    "corner", "end", "way", "place", "spot", "position", "direction", "thing", "something", "anything",
    "please", "robot", "arm",
}  # fmt: skip


class Detection(NamedTuple):
    bbox: BBox
    score: float


# ---------------------------------------------------------------- text -> nouns


@functools.cache
def _nlp():
    import spacy

    try:
        return spacy.load(SPACY_MODEL, disable=["ner"])  # the lemmatizer stays: it singularises nouns
    except OSError:
        raise RuntimeError(f"spaCy model missing: python -m spacy download {SPACY_MODEL}") from None


def extract_nouns(text: str) -> list[str]:
    """Object noun phrases in ``text``, in order, lowercased and singular.

    Each phrase is a run of adjectives and nouns that ends in a noun, so determiners, verbs,
    pronouns and prepositions are dropped: "put the red cups in the big bowl" -> ["red cup", "big bowl"].
    """
    phrases, run = [], []

    def close():
        while run and run[-1].pos_ == "ADJ":  # a phrase has to end in a noun
            run.pop()
        if run and run[-1].lemma_.lower() not in NOT_OBJECTS:
            words = [t.lower_ for t in run[:-1]] + [run[-1].lemma_.lower()]
            phrase = " ".join(words)
            if phrase not in phrases:
                phrases.append(phrase)
        run.clear()

    for token in _nlp()(text):
        if token.pos_ in ("NOUN", "PROPN", "ADJ") and token.is_alpha:
            run.append(token)
        else:
            close()
    close()
    return phrases


def target_object(text: str) -> str | None:
    """The object a command is about: its first noun phrase. "pick up the red cup" -> "red cup"."""
    nouns = extract_nouns(text)
    return nouns[0] if nouns else None


# ---------------------------------------------------------------- noun + frame -> box


class Detector:
    """YOLOE-v8-L prompted with text. ``model`` can be injected for tests."""

    def __init__(self, weights: str = WEIGHTS, device: str = "cuda", model=None):
        self.device = device
        self.model = model if model is not None else self._load(pathlib.Path(weights))
        self.classes: list[str] = []

    @staticmethod
    def _load(weights: pathlib.Path):
        from ultralytics import YOLOE

        # Ultralytics downloads into the working directory: run from the weights folder so both the
        # detector and its 570 MB MobileCLIP text encoder land (and are found again) there.
        weights.parent.mkdir(parents=True, exist_ok=True)
        with contextlib.chdir(weights.parent):
            model = YOLOE(weights.name)
            model.model.get_text_pe(["object"], cache_clip_model=True)  # load the text encoder once
        return model

    def prompt(self, classes: list[str]) -> None:
        """Set the names YOLOE looks for. Class ``i`` in its results is ``classes[i]``."""
        classes = list(classes)
        if classes != self.classes:
            # Embed with the cached text encoder: plain set_classes() reloads it from disk every time.
            embeddings = self.model.model.get_text_pe(classes, cache_clip_model=True)
            self.model.set_classes(classes, embeddings)
            self.classes = classes

    def detect(self, frame: np.ndarray, target: str, min_score: float = 0.3, others=()) -> Detection | None:
        """Best box for ``target`` in an RGB frame, or None if nothing scores at least ``min_score``.

        ``others`` are the command's other nouns. They are prompted too, so that in "put the cup
        in the bowl" the bowl is labelled bowl instead of being the best match for cup.
        """
        self.prompt([target, *(o for o in others if o != target)])
        bgr = np.ascontiguousarray(frame[..., ::-1])  # ultralytics treats arrays as OpenCV BGR
        result = self.model.predict(bgr, conf=min_score, device=self.device, verbose=False)[0]
        best = None
        for box, score, cls in zip(
            result.boxes.xyxy.tolist(), result.boxes.conf.tolist(), result.boxes.cls.tolist()
        ):
            if int(cls) == 0 and score >= min_score and (best is None or score > best.score):
                best = Detection(tuple(float(v) for v in box), float(score))
        return best


def describe(text: str, frame: np.ndarray, detector: Detector, min_score: float = 0.3) -> dict:
    """Everything the detector concluded about one command, as a JSON-ready dict."""
    nouns = extract_nouns(text)
    out = {"text": text, "nouns": nouns, "target": nouns[0] if nouns else None, "bbox": None, "score": None}
    if nouns:
        found = detector.detect(frame, nouns[0], min_score, others=nouns[1:])
        if found:
            out["bbox"] = [round(v, 1) for v in found.bbox]
            out["score"] = round(found.score, 3)
    return out


# ---------------------------------------------------------------- program


def _frames(args):
    """Yields a fresh RGB camera frame each time it is asked."""
    import cv2

    camera = cv2.VideoCapture(args.camera)
    if not camera.isOpened():
        raise SystemExit(f"cannot open camera {args.camera}")
    # Auto-exposure needs a few seconds after the camera opens; the first frames are near black.
    end = time.monotonic() + args.warmup
    while time.monotonic() < end:
        camera.read()
    try:
        while True:
            for _ in range(4):  # drop frames the driver buffered while we waited for speech
                camera.grab()
            ok, bgr = camera.read()
            if not ok:
                raise SystemExit(f"camera {args.camera} stopped delivering frames")
            if bgr.mean() < DARK:
                print(f"warning: the camera frame is very dark (mean {bgr.mean():.0f}/255)", file=sys.stderr)
            yield bgr[..., ::-1]
    finally:
        camera.release()


def _commands(args):
    """Command texts: --text, else lines piped on stdin, else the microphone."""
    if args.text:
        yield args.text
    elif not sys.stdin.isatty():
        for line in sys.stdin:
            if line.strip():
                yield line.strip()
    else:
        from voxjepa import stt

        while True:
            yield stt.listen()


def save_start_image(frame: np.ndarray, folder: pathlib.Path = START_IMG_DIR) -> pathlib.Path:
    """Write a captured RGB frame to ``folder`` as a timestamped JPEG and return its path."""
    import cv2

    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{datetime.datetime.now():%Y%m%d_%H%M%S_%f}.jpg"
    if not cv2.imwrite(str(path), np.ascontiguousarray(frame[..., ::-1])):
        raise OSError(f"could not write {path}")
    return path


def annotated_path(image: pathlib.Path) -> pathlib.Path:
    """``.../20261204_004815_338475.jpg`` -> ``.../20261204_004815_338475_annotated.jpg``."""
    return image.with_name(f"{image.stem}_annotated{image.suffix}")


def save_annotated_image(frame: np.ndarray, out: dict, image: pathlib.Path) -> pathlib.Path:
    """Write the RGB frame with the detection drawn on it next to ``image``; return its path.

    A found target gets a green box labelled with its name and score; otherwise the top-left
    corner says what was looked for and that it was not found.
    """
    import cv2

    canvas = frame[..., ::-1].copy()  # BGR copy, so the caller's frame is left untouched
    font = cv2.FONT_HERSHEY_SIMPLEX
    if out["bbox"]:
        x0, y0, x1, y1 = (int(v) for v in out["bbox"])
        label = f"{out['target']} {out['score']:.2f}"
        cv2.rectangle(canvas, (x0, y0), (x1, y1), (0, 220, 0), 2)
        (w, h), _ = cv2.getTextSize(label, font, 0.6, 2)
        top = y0 - h - 8 if y0 - h - 8 >= 0 else y0  # label above the box, or inside it at the top edge
        cv2.rectangle(canvas, (x0, top), (x0 + w + 6, top + h + 8), (0, 220, 0), -1)
        cv2.putText(canvas, label, (x0 + 3, top + h + 3), font, 0.6, (0, 0, 0), 2)
    else:
        message = f"{out['target']}: not found" if out["target"] else "no object named"
        cv2.putText(canvas, message, (8, 24), font, 0.7, (0, 0, 255), 2)
    path = annotated_path(image)
    if not cv2.imwrite(str(path), canvas):
        raise OSError(f"could not write {path}")
    return path


def main(argv=None) -> None:
    import yaml

    config = pathlib.Path("config.yaml")
    cfg = yaml.safe_load(config.read_text()) if config.exists() else {}
    det_cfg = cfg.get("detector", {})
    camera = next(iter(cfg.get("cameras", {}).values()), {}).get("index", 0)

    parser = argparse.ArgumentParser(description="Find the object a spoken command names.")
    parser.add_argument("--text", help="command text; default: lines on stdin, else the microphone")
    parser.add_argument("--camera", type=int, default=camera, help=f"OpenCV camera index (default {camera})")
    parser.add_argument("--warmup", type=float, default=3.0, help="seconds to let auto-exposure settle")
    parser.add_argument("--min-score", type=float, default=cfg.get("thresholds", {}).get("detect_score", 0.3))
    parser.add_argument("--weights", default=det_cfg.get("weights", WEIGHTS))
    parser.add_argument("--device", default=det_cfg.get("device", "cuda"))
    args = parser.parse_args(argv)

    detector = Detector(args.weights, args.device)
    frames = _frames(args)
    try:
        for text in _commands(args):
            frame = next(frames)
            image = save_start_image(frame)
            out = describe(text, frame, detector, args.min_score)
            out |= {"image": str(image), "annotated": str(save_annotated_image(frame, out, image))}
            print(json.dumps(out), flush=True)
    except KeyboardInterrupt:
        print(file=sys.stderr)


if __name__ == "__main__":
    main()
