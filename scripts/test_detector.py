"""Live camera view with YOLOE-v8-L detections drawn on every frame.

By default it runs YOLOE-v8-L prompt-free (``yoloe-v8l-seg-pf.pt``), which labels anything from
its built-in vocabulary of 4,585 classes. Give it names or a command instead and it runs the exact
model detector.py uses (``yoloe-v8l-seg.pt``, prompted with text):

    python scripts/test_detector.py                                   # everything it recognises
    python scripts/test_detector.py --classes cup bottle "red ball"   # only these
    python scripts/test_detector.py --text "put the red cup in the bowl"  # the command's nouns

Keys in the window: q or Esc quits, s saves the frame and its annotated copy to voxjepa/start img/.
"""

import argparse
import contextlib
import pathlib
import sys
import time

import cv2
import yaml

from voxjepa import detector

PROMPT_FREE_WEIGHTS = "checkpoints/yoloe-v8l-seg-pf.pt"
WINDOW = "YOLOE-v8-L live"


def load_prompt_free(weights: str):
    from ultralytics import YOLOE

    weights = pathlib.Path(weights)
    weights.parent.mkdir(parents=True, exist_ok=True)
    with contextlib.chdir(weights.parent):  # ultralytics downloads into the working directory
        return YOLOE(weights.name)


def main(argv=None) -> None:
    config = pathlib.Path("config.yaml")
    cfg = yaml.safe_load(config.read_text()) if config.exists() else {}
    det_cfg = cfg.get("detector", {})
    camera = next(iter(cfg.get("cameras", {}).values()), {}).get("index", 0)

    parser = argparse.ArgumentParser(description="Live YOLOE-v8-L detections on the camera feed.")
    what = parser.add_mutually_exclusive_group()
    what.add_argument("--classes", nargs="+", help="only look for these names")
    what.add_argument("--text", help="only look for the nouns in this command, as detector.py does")
    parser.add_argument("--camera", type=int, default=camera, help=f"OpenCV camera index (default {camera})")
    parser.add_argument("--min-score", type=float, default=0.3)
    parser.add_argument("--weights", default=det_cfg.get("weights", detector.WEIGHTS))
    parser.add_argument("--pf-weights", default=PROMPT_FREE_WEIGHTS)
    parser.add_argument("--device", default=det_cfg.get("device", "cuda"))
    args = parser.parse_args(argv)

    classes = args.classes or (detector.extract_nouns(args.text) if args.text else None)
    if args.text and not classes:
        raise SystemExit(f"no object nouns in {args.text!r}")
    if classes:
        finder = detector.Detector(args.weights, args.device)  # the same model and prompting as detector.py
        finder.prompt(classes)
        model = finder.model
        print(f"looking for: {', '.join(classes)}", file=sys.stderr)
    else:
        model = load_prompt_free(args.pf_weights)
        print(f"prompt-free: {len(model.names)} classes", file=sys.stderr)

    cap = cv2.VideoCapture(args.camera, cv2.CAP_V4L2)
    if not cap.isOpened():
        raise SystemExit(f"cannot open camera {args.camera}")
    # Compressed frames: uncompressed YUYV manages ~4.5 fps over usbipd, MJPG gets the full 30.
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_FPS, 30)
    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    print("q / Esc: quit   s: save snapshot", file=sys.stderr)

    fps, last = 0.0, time.perf_counter()
    try:
        while True:
            ok, frame = cap.read()  # BGR, which is what ultralytics expects
            if not ok:
                raise SystemExit(f"camera {args.camera} stopped delivering frames")
            result = model.predict(frame, conf=args.min_score, device=args.device, verbose=False)[0]
            view = result.plot()  # boxes, masks and labels, drawn on a copy

            now = time.perf_counter()
            fps = 0.9 * fps + 0.1 / max(now - last, 1e-6)
            last = now
            status = f"{fps:4.1f} fps   {len(result.boxes)} objects"
            corner = (8, view.shape[0] - 10)  # bottom-left, clear of the labels along the top
            cv2.putText(view, status, corner, cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 4)
            cv2.putText(view, status, corner, cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
            cv2.imshow(WINDOW, view)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27) or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                break
            if key == ord("s"):
                image = detector.save_start_image(frame[..., ::-1])
                annotated = detector.annotated_path(image)
                cv2.imwrite(str(annotated), view)
                print(f"saved {image} and {annotated.name}", file=sys.stderr)
    except KeyboardInterrupt:
        pass
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
