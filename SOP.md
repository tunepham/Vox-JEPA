# Vox-JEPA — Setup and Operating Procedure

This guide takes a fresh machine to a working speech → object-detection pipeline, then lists the
errors met so far and how to fix each one. Commands run in the Ubuntu (WSL) terminal unless they
are marked **PowerShell**, which means a Windows PowerShell window.

Contents

1. [What works today](#1-what-works-today)
2. [Requirements](#2-requirements)
3. [One-time system setup](#3-one-time-system-setup)
4. [Attach the USB devices to WSL](#4-attach-the-usb-devices-to-wsl)
5. [Python environment](#5-python-environment)
6. [Configuration](#6-configuration)
7. [Running the code](#7-running-the-code)
8. [Checking devices](#8-checking-devices)
9. [Troubleshooting](#9-troubleshooting)
10. [Quick-start checklist](#10-quick-start-checklist)

---

## 1. What works today

| Part | File | State |
|---|---|---|
| Speech to text (Whistle) | `voxjepa/stt.py` | Works, push-to-talk |
| Noun extraction + object detection (spaCy + YOLOE-v8-L) | `voxjepa/detector.py` | Works on the live camera |
| Live annotated camera view | `scripts/test_detector.py` | Works (needs the window libraries, step 3.3) |
| Keyboard jogging of the arm | `scripts/jog.py` | Works on the SO-101 |
| World model, planner, robot wrapper | `voxjepa/world_model.py`, `planner.py`, `robot.py` | Written and unit-tested; not yet run on the arm |
| Goal latent (Box 3) | `voxjepa/goal.py` | **Stub** — so the full loop `voxjepa` (`main.py`) cannot run end to end yet |

---

## 2. Requirements

**Hardware**
- NVIDIA GPU with a current Windows driver (tested on an RTX 4070 Ti, 12 GB).
- USB webcam with a built-in microphone (tested: "1080P Web Camera", USB ID `2bdf:0280`).
- SO-101 follower arm on a USB serial adapter (shows up as `/dev/ttyACM0`), for the robot parts.

**Software**
- Windows 11 with WSL2 and Ubuntu 26.04 (WSLg, the built-in Linux GUI support, comes with it).
- [usbipd-win](https://github.com/dorssel/usbipd-win), to pass USB devices from Windows into WSL.
- Miniconda (for a Python 3.12 interpreter) and git.
- About 2 GB of free disk for model weights.

Check the GPU is visible from WSL:

```bash
nvidia-smi
```

---

## 3. One-time system setup

### 3.1 Audio libraries (microphone)

```bash
sudo apt install libportaudio2 libasound2-plugins
```

### 3.2 Device permissions

Your user must be in `audio` (microphone), `video` (camera) and `dialout` (robot serial port):

```bash
sudo usermod -aG audio,video,dialout $USER
```

Group changes only apply to new logins. Restart WSL — **PowerShell**:

```powershell
wsl --shutdown
```

Reopen the Ubuntu terminal and confirm:

```bash
groups
```

### 3.3 Window libraries (live camera view)

OpenCV's display windows need two X11 libraries that a minimal Ubuntu does not include:

```bash
sudo apt install libsm6 libice6
```

### 3.4 Optional diagnostic tools

```bash
sudo apt install v4l-utils alsa-utils usbutils
```

---

## 4. Attach the USB devices to WSL

USB devices belong to Windows until you hand them to WSL. Do this from **PowerShell**.

List devices and note the BUSID of the webcam (and the robot's serial adapter):

```powershell
usbipd list
```

The first time only, share each device (needs an **administrator** PowerShell):

```powershell
usbipd bind --busid 1-7
```

Attach it to WSL (repeat after every `wsl --shutdown` or reboot):

```powershell
usbipd attach --wsl --busid 1-7
```

To have it re-attach automatically whenever WSL restarts (keeps that PowerShell window busy):

```powershell
usbipd attach --wsl --busid 1-7 --auto-attach
```

> **Important:** a device attached to WSL is no longer available to Windows. Attaching the webcam
> also takes its microphone away from Windows — see [error 9.6](#96-alsa-pulse_prepare-unable-to-create-stream-timeout).

Confirm in WSL:

```bash
lsusb
```

```bash
ls -l /dev/video* /dev/snd/
```

---

## 5. Python environment

All project libraries live in a virtual environment, `.venv`, inside the project folder. Do **not**
use the `lerobot` conda environment to run the code — see [error 9.1](#91-modulenotfounderror-no-module-named-ultralytics).

### 5.1 Create it

```bash
cd /home/jp/vox_jepa/.claude/worktrees/project-layout-structure-74985a
```

```bash
/home/jp/miniconda3/envs/lerobot/bin/python -m venv .venv
```

(Any Python 3.12 works as the base; this one is already on the machine.)

### 5.2 Install the libraries

```bash
.venv/bin/pip install -r requirements.txt
```

```bash
.venv/bin/pip install -e . --no-deps
```

The second command installs the `voxjepa` package itself in editable mode, so code changes take
effect without reinstalling. `requirements.txt` already includes the spaCy English model.

### 5.3 Activate it (every new terminal)

```bash
conda deactivate
```

```bash
source .venv/bin/activate
```

The prompt now starts with `(.venv)`. Alternatively, skip activation and call `.venv/bin/python`
directly, as the commands in this guide do.

### 5.4 Model weights

Downloaded automatically on first use; nothing to do by hand.

| Model | Where it goes | Size |
|---|---|---|
| Whistle (speech to text) | `~/.cache/cactus/` | 17 MB |
| YOLOE-v8-L, text-prompted (`yoloe-v8l-seg.pt`) | `checkpoints/` | 107 MB |
| MobileCLIP text encoder (`mobileclip_blt.ts`) | `checkpoints/` | 572 MB |
| YOLOE-v8-L, prompt-free (`yoloe-v8l-seg-pf.pt`) | `checkpoints/` | 110 MB |
| V-JEPA 2-AC ViT-g (world model) | `~/.cache/torch/hub/` | several GB |

`checkpoints/` is git-ignored. Always run commands **from the project folder** so these paths
resolve — see [error 9.11](#911-a-570-mb-file-downloads-again-or-lands-in-the-wrong-folder).

### 5.5 Check the install

```bash
.venv/bin/python -m pytest
```

All tests should pass. They use fake hardware and fake models, so they need no camera, mic or GPU.

---

## 6. Configuration

Settings live in `config.yaml` in the project folder. The ones you are most likely to change:

| Key | Meaning |
|---|---|
| `robot.port` | Serial port of the arm, usually `/dev/ttyACM0` |
| `robot.id` | Calibration name under `~/.cache/huggingface/lerobot/calibration` |
| `robot.urdf_path` | SO-101 URDF for inverse kinematics (download `so101_new_calib.urdf` from the SO-ARM100 repo) |
| `cameras.front.index` | OpenCV camera number; `0` means `/dev/video0` |
| `stt.backend` | `auto` (recommended), `alsa` or `sounddevice` |
| `stt.device` | `null` for the first microphone, or e.g. `/dev/snd/pcmC0D0c` |
| `stt.language` | `en`, `de`, `fr`, `es`, `it`, `nl`, `pl`, or `null` to detect |
| `detector.device` | `cuda` (GPU) or `cpu` |
| `thresholds.detect_score` | Minimum detector confidence (default `0.3`) |

---

## 7. Running the code

All commands below are run from the project folder:

```bash
cd /home/jp/vox_jepa/.claude/worktrees/project-layout-structure-74985a
```

### 7.1 Speech to text

```bash
.venv/bin/python -m voxjepa.stt
```

Press **Enter** to start talking, **Enter** again to stop. Each transcript is printed on its own
line; prompts go to stderr so the output can be piped. **Ctrl+C** quits.

### 7.2 Object detector on a typed command

```bash
.venv/bin/python -m voxjepa.detector --text "pick up the red cup"
```

What happens:
1. The camera opens and waits 3 s for auto-exposure (`--warmup` changes this).
2. spaCy pulls the noun phrases out of the text: `["red cup"]`. The first one is the target.
3. YOLOE-v8-L, prompted with those nouns, finds the best box for the target.
4. One JSON line is printed:

```
{"text": "pick up the red cup", "nouns": ["red cup"], "target": "red cup",
 "bbox": [x0, y0, x1, y1], "score": 0.72, "image": ".../start img/<time>.jpg",
 "annotated": ".../start img/<time>_annotated.jpg"}
```

`bbox` is `null` when the target is not found. Images are saved in `voxjepa/start img/`: the raw
frame and a copy with the box drawn on it, named with the suffix `_annotated`.

Options: `--camera N`, `--min-score 0.2`, `--warmup 5`, `--device cpu`.

### 7.3 Speech → detector

```bash
.venv/bin/python -m voxjepa.stt | .venv/bin/python -m voxjepa.detector
```

Speak a command such as "pick up the blue cup"; the detector prints a JSON line for each one.
Running the detector on its own with no `--text` and nothing piped in also listens on the microphone.

### 7.3a `vox` — speech and detector in one program (recommended)

`vox` loads both models and opens the camera once, then answers each command within about a second.
It reads the camera continuously in the background, so every detection uses a fresh, well-exposed
frame.

```bash
.venv/bin/vox
```

Press **Enter**, speak, press **Enter**. Example output:

```
"put the bottle next to the wallet" -> bottle: found, score 0.82, box (328,153)-(379,257), centre (353, 205)
    saved 20261204_224004_296003_annotated.jpg
```

Type commands instead of speaking (handy when the microphone is not working):

```bash
.venv/bin/vox --type
```

One JSON line per command, for other programs to read:

```bash
.venv/bin/vox --json
```

Other options: `--camera N`, `--min-score 0.2`, `--warmup 5`, `--no-save`, `--device cpu`.
Images go to `voxjepa/start img/` as with the detector. **Ctrl+C** quits.

### 7.4 Live annotated camera view

Everything the model recognises (prompt-free mode, 4,585 classes):

```bash
.venv/bin/python scripts/test_detector.py
```

Only the nouns in a command, exactly as `detector.py` does:

```bash
.venv/bin/python scripts/test_detector.py --text "put the blue cup on the wallet"
```

Only a given list:

```bash
.venv/bin/python scripts/test_detector.py --classes cup bottle "red ball"
```

In the window: **q** or **Esc** quits, **s** saves the frame and its annotated copy to
`voxjepa/start img/`. Raise `--min-score` if the prompt-free view is cluttered.

### 7.5 Robot tools

Jog the arm from the keyboard (hold `q/a`, `w/s`, … to move joints, `x` to quit):

```bash
.venv/bin/python scripts/jog.py
```

Compare forward and inverse kinematics against the real arm without moving it (needs the URDF):

```bash
.venv/bin/python scripts/check_ik.py
```

Save the current camera view as a goal image:

```bash
.venv/bin/python scripts/record_goal_images.py cup
```

### 7.6 Tests and lint

```bash
.venv/bin/python -m pytest
```

```bash
.venv/bin/ruff check .
```

---

## 8. Checking devices

| What | Command |
|---|---|
| USB devices in WSL | `lsusb` |
| USB tree with speeds | `lsusb -t` |
| USB devices on Windows (**PowerShell**) | `usbipd list` |
| Camera device files | `ls -l /dev/video*` |
| Cameras by name | `v4l2-ctl --list-devices` |
| Camera formats and frame rates | `v4l2-ctl -d /dev/video0 --list-formats-ext` |
| Microphone device files | `ls -l /dev/snd/` |
| Microphones by name | `arecord -l` |
| Robot serial port | `ls -l /dev/ttyACM* /dev/ttyUSB*` |
| Serial ports by name | `ls -l /dev/serial/by-id/` |
| Kernel messages while plugging in | `sudo dmesg -w` |
| Your device permissions | `groups` |
| Which program holds a device | `sudo fuser -v /dev/video0` |
| GPU | `nvidia-smi` |

---

## 9. Troubleshooting

### 9.1 `ModuleNotFoundError: No module named 'ultralytics'`

(or `spacy`, `cactus`, `voxjepa`.)

**Cause:** the command ran with the wrong Python, usually the `lerobot` conda environment. The
project's libraries are only installed in `.venv`.

**Fix:** use `.venv/bin/python …`, or activate it first:

```bash
conda deactivate && source .venv/bin/activate
```

Check which Python you are using:

```bash
which python
```

### 9.2 `import lerobot` fails in the `lerobot` conda environment

**Cause:** that environment's editable lerobot install points at `/home/jp/so101/lerobot`, which
no longer exists.

**Fix:** use `.venv`, which has its own lerobot. To repair the conda environment anyway:

```bash
/home/jp/miniconda3/envs/lerobot/bin/pip install -e "/home/jp/vox_jepa/lerobot[feetech]"
```

### 9.3 `OSError: PortAudio library not found`

**Cause:** the PortAudio system library is missing.

**Fix:**

```bash
sudo apt install libportaudio2 libasound2-plugins
```

### 9.4 `PortAudioError: ... 'PulseAudio_Initialize: Can't connect to server'`

**Cause:** WSL's built-in audio server (WSLg PulseAudio) has hung and stops accepting connections.
`stt.py` now explains this instead of showing a bare traceback.

**Fix — PowerShell:**

```powershell
wsl --shutdown
```

Reopen the terminal, then re-attach USB devices (section 4). Also check that Windows Settings ›
Privacy & security › Microphone › "Let desktop apps access your microphone" is on.

### 9.5 `stt.py` hangs at "Press Enter to talk"

**Cause:** the same hung audio server; the program waits forever for it.

**Fix:** press **Ctrl+C**, then follow 9.4.

### 9.6 `ALSA pulse_prepare: Unable to create stream: Timeout`

Also printed: `Expression 'alsa_snd_pcm_prepare( stream->capture.pcm )' failed`.

**Cause:** the webcam (which has the only microphone) is attached to WSL, so Windows has no
microphone left to forward through its audio server. The request waits for audio that never comes.

**Fix:** let `stt.py` read the microphone directly through ALSA instead of the audio server. This is
the default (`stt.backend: auto` in `config.yaml`) whenever a microphone is present under
`/dev/snd/`. It needs your user in the `audio` group — see 9.7.

### 9.7 `No permission to open the microphone at /dev/snd/pcmC0D0c`

**Cause:** your user is not in the `audio` group.

**Fix:**

```bash
sudo usermod -aG audio $USER
```

Then restart WSL — **PowerShell:**

```powershell
wsl --shutdown
```

Reopen the terminal, re-attach the webcam (section 4), and confirm with `groups`.

### 9.8 `cannot open camera 0` / `Camera index out of range`

**Cause:** the webcam is not attached to WSL — `ls /dev/video*` shows nothing. Every
`wsl --shutdown` or reboot detaches USB devices.

**Fix — PowerShell:**

```powershell
usbipd attach --wsl --busid 1-7
```

Use `--auto-attach` to make it stick (section 4). Check with `v4l2-ctl --list-devices`.

### 9.9 The saved frame is almost black and nothing is detected

**Cause:** the camera's auto-exposure needs a few seconds after it opens; the very first frames are
dark. The detector now waits 3 s and prints a warning if a frame is still very dark.

**Fix:** turn on a light, or wait longer:

```bash
.venv/bin/python -m voxjepa.detector --text "pick up the cup" --warmup 6
```

### 9.10 The target is not found (`"bbox": null`) although it is in view

**Causes and fixes**
- **The description does not match.** "red bus" scored 0.17 on a blue bus. Describe what is
  really there, or drop the adjective ("cup" instead of "red cup").
- **Confidence just below the threshold.** Try `--min-score 0.2`.
- **Only the head noun is used.** "the man in the black jacket" searches for "man"; the phrase
  after "in" is a second noun, not a filter.
- **No noun in the command.** "move it to the left" has no object; the target is `null`.

Use the live view (7.4) to see what the model detects and how confident it is.

### 9.11 A 570 MB file downloads again, or lands in the wrong folder

**Cause:** ultralytics saves weights into the current working directory. The code points it at
`checkpoints/`, but only relative to the folder you start from.

**Fix:** always run from the project folder. If a stray `mobileclip_blt.ts` or `yoloe-*.pt`
appears elsewhere, delete it; the copies in `checkpoints/` are the ones used.

### 9.12 `RuntimeError: spaCy model missing`

**Fix:**

```bash
.venv/bin/python -m spacy download en_core_web_sm
```

### 9.13 `Could not load the Qt platform plugin "xcb"` (live view aborts)

The message also says "This application failed to start because no Qt platform plugin could be
initialized". Run the viewer with Qt's plugin debugging on and filter for the missing libraries:

```bash
QT_DEBUG_PLUGINS=1 .venv/bin/python scripts/test_detector.py 2>&1 | grep -i "cannot load"
```

If it reports `libSM.so.6: cannot open shared object file`, install the window libraries:

```bash
sudo apt install libsm6 libice6
```

If another `.so` is named, install the package that provides it. Search for the file name:

```bash
apt-file search libNAME.so
```

### 9.14 The live view runs at only ~4–5 fps

**Cause:** OpenCV asks the webcam for uncompressed YUYV video, which is slow over usbipd.

**Fix:** already handled in `scripts/test_detector.py`, which requests MJPG (30 fps). Check what the
camera offers with `v4l2-ctl -d /dev/video0 --list-formats-ext`.

### 9.15 `sudo: interactive authentication is required`

**Cause:** a tool or script tried `sudo` without a terminal to type the password into.

**Fix:** run the `sudo …` command yourself in the Ubuntu terminal.

### 9.16 The full loop `voxjepa` raises `NotImplementedError`

**Cause:** `goal.py` (turning text and a box into a goal latent) is still a stub.

**Fix:** none yet. Run the working parts individually (section 7).

---

## 10. Quick-start checklist

After a reboot or `wsl --shutdown`:

1. **PowerShell:** `usbipd attach --wsl --busid 1-7` (webcam) and the robot adapter if needed.
2. **Ubuntu:** `cd /home/jp/vox_jepa/.claude/worktrees/project-layout-structure-74985a`
3. `source .venv/bin/activate`
4. Check devices: `ls /dev/video* /dev/snd/ /dev/ttyACM*`
5. Run: `vox` (or `vox --type` to type commands)
