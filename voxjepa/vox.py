"""vox: speak a command, find the object it names. Speech-to-text and the detector in one program.

Compared with piping ``voxjepa.stt`` into ``voxjepa.detector``, vox loads both models and opens the
camera once, up front, then keeps a fresh frame ready, so each command is answered right away:

    vox                          # push-to-talk: Enter, speak, Enter
    vox --type                   # type commands instead of speaking
    vox --json                   # one JSON line per command on stdout, for other programs

Each command prints what was heard, the target noun, and where it is. The camera frame and a copy
with the box drawn on it are saved to ``voxjepa/start img/`` (``<time>.jpg``, ``<time>_annotated.jpg``).
"""

import argparse
import inspect
import json
import pathlib
import sys
import threading
import time

import numpy as np
import yaml

from voxjepa import detector, stt


class Camera:
    """Reads the camera on a background thread and always holds the newest RGB frame.

    Reading continuously keeps auto-exposure settled and avoids handing out a stale frame that sat
    in the driver's buffer while the user was speaking.
    """

    def __init__(self, index: int, width: int = 640, height: int = 480, fps: int = 30, warmup: float = 3.0):
        import cv2

        self.cap = cv2.VideoCapture(index, cv2.CAP_V4L2)
        if not self.cap.isOpened():
            raise SystemExit(f"cannot open camera {index}: is it attached to WSL? (SOP.md, error 9.8)")
        # MJPG: uncompressed YUYV manages ~4.5 fps over usbipd, MJPG the full 30 (SOP.md, error 9.14).
        self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self.cap.set(cv2.CAP_PROP_FPS, fps)
        self._frame: np.ndarray | None = None
        self._error: str | None = None
        self._lock = threading.Lock()
        self._running = True
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        time.sleep(warmup)  # auto-exposure: the first frames after opening are near black

    def _loop(self) -> None:
        failures = 0
        while self._running:
            ok, bgr = self.cap.read()
            if not ok:
                failures += 1
                if failures > 30:
                    self._error = "camera stopped delivering frames"
                    return
                time.sleep(0.03)
                continue
            failures = 0
            with self._lock:
                self._frame = bgr[..., ::-1].copy()  # RGB

    def frame(self) -> np.ndarray:
        """The newest RGB frame."""
        deadline = time.monotonic() + 5
        while True:
            if self._error:
                raise SystemExit(self._error)
            with self._lock:
                if self._frame is not None:
                    return self._frame.copy()
            if time.monotonic() > deadline:
                raise SystemExit("no frame from the camera after 5 s")
            time.sleep(0.02)

    def close(self) -> None:
        self._running = False
        self._thread.join(timeout=2)
        self.cap.release()


def listener(stt_cfg: dict, typed: bool):
    """A function that waits for the next command and returns its text."""
    if typed:

        def ask() -> str:
            while True:
                print("command> ", end="", file=sys.stderr, flush=True)
                line = sys.stdin.readline()
                if not line:
                    raise EOFError
                if line.strip():
                    return line.strip()

        return ask
    # Pass only the settings this version of stt.listen accepts.
    accepted = inspect.signature(stt.listen).parameters
    kwargs = {k: v for k, v in stt_cfg.items() if k in accepted}
    return lambda: stt.listen(**kwargs)


def handle(text: str, camera, finder: detector.Detector, min_score: float, save: bool = True) -> dict:
    """One command: nouns -> fresh frame -> detection -> saved images. Returns the result dict."""
    frame = camera.frame()
    out = detector.describe(text, frame, finder, min_score)
    if save:
        image = detector.save_start_image(frame)
        out |= {"image": str(image), "annotated": str(detector.save_annotated_image(frame, out, image))}
    return out


def summary(out: dict) -> str:
    """A one-line, human-readable account of a result."""
    if not out["target"]:
        line = f'"{out["text"]}" -> no object named'
    elif out["bbox"]:
        x0, y0, x1, y1 = (round(v) for v in out["bbox"])
        centre = ((x0 + x1) // 2, (y0 + y1) // 2)
        line = f'"{out["text"]}" -> {out["target"]}: found, score {out["score"]:.2f}, box ({x0},{y0})-({x1},{y1}), centre {centre}'
    else:
        line = f'"{out["text"]}" -> {out["target"]}: not found'
    if out.get("annotated"):
        line += f"\n    saved {pathlib.Path(out['annotated']).name}"
    return line


def main(argv=None) -> None:
    config = pathlib.Path("config.yaml")
    cfg = yaml.safe_load(config.read_text()) if config.exists() else {}
    cam_cfg = next(iter(cfg.get("cameras", {}).values()), {})
    det_cfg = cfg.get("detector", {})

    parser = argparse.ArgumentParser(prog="vox", description="Speak a command, find the object it names.")
    parser.add_argument("--type", action="store_true", help="type commands instead of speaking them")
    parser.add_argument("--json", action="store_true", help="print one JSON line per command on stdout")
    parser.add_argument("--camera", type=int, default=cam_cfg.get("index", 0))
    parser.add_argument("--min-score", type=float, default=cfg.get("thresholds", {}).get("detect_score", 0.3))
    parser.add_argument("--warmup", type=float, default=3.0, help="seconds for the camera's auto-exposure")
    parser.add_argument("--no-save", action="store_true", help="do not save frames to voxjepa/start img/")
    parser.add_argument("--weights", default=det_cfg.get("weights", detector.WEIGHTS))
    parser.add_argument("--device", default=det_cfg.get("device", "cuda"))
    args = parser.parse_args(argv)

    def status(message: str) -> None:
        print(message, file=sys.stderr, flush=True)

    status("loading the detector (YOLOE-v8-L)...")
    finder = detector.Detector(args.weights, args.device)
    detector.extract_nouns("warm up")  # load spaCy now rather than on the first command
    next_command = listener(cfg.get("stt", {}), args.type)
    if not args.type:
        status("loading speech-to-text (Whistle)...")
        stt._model()
    status("opening the camera...")
    camera = Camera(args.camera, cam_cfg.get("width", 640), cam_cfg.get("height", 480), warmup=args.warmup)
    status("ready. Ctrl+C to quit.\n")

    try:
        while True:
            text = next_command()
            out = handle(text, camera, finder, args.min_score, save=not args.no_save)
            if args.json:
                print(json.dumps(out), flush=True)
            else:
                print(summary(out), flush=True)
    except (KeyboardInterrupt, EOFError):
        status("")
    finally:
        camera.close()


if __name__ == "__main__":
    main()
