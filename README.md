# Vox-JEPA
Language-Controlled Latent Planning for Robotic Manipulation

## Layout

```
voxjepa/
  stt.py          Box 1: push-to-talk microphone -> text (Whistle)
  detector.py     Box 2: command text -> target noun (spaCy) -> bbox (YOLOE-v8-L)
  goal.py         Box 3: (text, bbox, frame) -> goal latent
  world_model.py  V-JEPA 2 encoder + AC predictor: load(), encode(), rollout()
  planner.py      Box 4: CEM over action sequences
  robot.py        Boxes 5-6: LeRobot wrapper (IK, clamp, send, get frames)
  main.py         the control loop
  vox.py          stt + detector in one program: speak a command, find the object (`vox`)
scripts/          one-off tools: jog.py, check_ik.py, record_goal_images.py
tests/            per-module tests, no hardware or weights needed
config.yaml       ports, camera IDs, CEM params, thresholds
```

## Setup

Step-by-step setup, run instructions and fixes for common errors: [SOP.md](SOP.md).

Needs Python 3.12+ and a checkout of [lerobot](https://github.com/huggingface/lerobot).

```bash
pip install -e "path/to/lerobot[feetech,placo-dep]"
pip install -e ".[dev]"
```

Speech-to-text is [Whistle](https://cactuscompute.com/blog/whistle); the engine and its 17 MB weights
download to `~/.cache/cactus` on first use. Microphone capture needs PortAudio; a USB microphone attached to WSL is read
directly through ALSA (see SOP.md, errors 9.4-9.7):

```bash
sudo apt install libportaudio2 libasound2-plugins
```

The detector is [YOLOE](https://github.com/THU-MIG/yoloe)-v8-L run through `ultralytics`; its weights
and MobileCLIP text encoder (~700 MB) download to `checkpoints/` on first use.

IK needs the SO-101 URDF (`so101_new_calib.urdf` from the SO-ARM100 repo); point `robot.urdf_path`
in `config.yaml` at it.

## Usage

```bash
voxjepa                                  # run the control loop with ./config.yaml
vox                                      # speak a command, get the object's box (vox --type to type)
python -m voxjepa.stt                    # push-to-talk on its own; prints one transcript per line
python -m voxjepa.stt | python -m voxjepa.detector            # speak, then find the object on camera
python -m voxjepa.detector --text "pick up the red cup"  # frame + _annotated copy in voxjepa/start img/
python scripts/test_detector.py           # live camera view, everything YOLOE-v8-L recognises
python scripts/jog.py                    # jog the arm from the keyboard
python scripts/check_ik.py               # compare FK/IK with the real arm, without moving it
python scripts/record_goal_images.py cup # save the camera view to data/goals/cup.png
pytest
```
