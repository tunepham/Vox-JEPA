"""Box 1: audio -> text, with Cactus Compute's Whistle running on the CPU.

``python -m voxjepa.stt`` runs the push-to-talk loop on its own. Each transcript is printed as one
line on stdout and everything else (prompts, status) goes to stderr, so the output can be piped:

    python -m voxjepa.stt | python -m voxjepa.detector
"""

import ctypes
import ctypes.util
import functools
import glob
import os
import re
import sys
import threading

import numpy as np

SAMPLE_RATE = 16_000  # what Whistle expects

NO_AUDIO_SERVER = """\
The PulseAudio server that carries the microphone into WSL is not answering. Under WSL2 it
sometimes hangs; restart WSL from Windows PowerShell with `wsl --shutdown`, then reopen the
terminal. Also check Windows Settings > Privacy & security > Microphone > "Let desktop apps
access your microphone" is on."""

NO_ALSA_ACCESS = """\
No permission to open the microphone at {path}: your user is not in the `audio` group.
Run `sudo usermod -aG audio $USER`, then restart WSL (`wsl --shutdown` in Windows PowerShell)
and reopen the terminal."""


@functools.cache
def _model():
    import cactus

    # The Whistle class rather than cactus.transcribe(), which reports usage counts on every call.
    return cactus.Whistle()  # downloads the engine and the 17 MB weights to the local cache on first use


def transcribe(
    audio: np.ndarray, sample_rate: int, language: str | None = "en", keywords: list[str] | None = None
) -> str:
    """Mono float audio in [-1, 1] -> transcript.

    ``language`` is one of en, de, fr, es, it, nl, pl, or None to detect it. ``keywords`` are words
    or phrases to bias the decoder towards, e.g. the object names the robot knows about.
    """
    audio = np.asarray(audio, dtype=np.float32)
    if audio.size == 0:
        return ""
    if sample_rate != SAMPLE_RATE:
        import soxr

        audio = soxr.resample(audio, sample_rate, SAMPLE_RATE, quality="HQ")
    return _model().transcribe(audio, language=language, keywords=keywords)["text"].strip()


def _prompt(message: str) -> None:
    """Show ``message`` on stderr and wait for Enter. Raises EOFError if stdin closes."""
    print(message, end="", file=sys.stderr, flush=True)
    if not sys.stdin.readline():
        raise EOFError


# ---------------------------------------------------------------- direct ALSA capture
#
# Under WSL2 a USB microphone attached with usbipd (e.g. a webcam's) shows up as a Linux sound card,
# but WSL's PulseAudio server only forwards microphones that Windows itself still has, so going
# through PortAudio/PulseAudio times out. Reading the card through libasound avoids the server.

_PCM_CAPTURE = re.compile(r"pcmC(\d+)D(\d+)c$")


def alsa_capture_devices() -> list[str]:
    """Capture device files of the local sound cards, e.g. ["/dev/snd/pcmC0D0c"]."""
    return sorted(path for path in glob.glob("/dev/snd/pcmC*D*c") if _PCM_CAPTURE.search(path))


@functools.cache
def _asound():
    lib = ctypes.CDLL(ctypes.util.find_library("asound") or "libasound.so.2")
    lib.snd_pcm_open.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_char_p, ctypes.c_int, ctypes.c_int]
    lib.snd_pcm_set_params.argtypes = [ctypes.c_void_p] + [ctypes.c_int] * 3 + [ctypes.c_uint] * 3
    lib.snd_pcm_readi.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_ulong]
    lib.snd_pcm_readi.restype = ctypes.c_long
    lib.snd_pcm_recover.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
    lib.snd_pcm_close.argtypes = [ctypes.c_void_p]
    lib.snd_strerror.argtypes = [ctypes.c_int]
    lib.snd_strerror.restype = ctypes.c_char_p
    return lib


class AlsaCapture:
    """Records 16-bit mono at ``rate`` from an ALSA device on a background thread."""

    CAPTURE, S16_LE, RW_INTERLEAVED = 1, 2, 3  # ALSA enum values
    BLOCK = 0.05  # seconds per read, so stopping takes at most this long

    def __init__(self, path: str, rate: int = SAMPLE_RATE, lib=None):
        if not os.access(path, os.R_OK | os.W_OK):
            raise RuntimeError(NO_ALSA_ACCESS.format(path=path))
        card, dev = _PCM_CAPTURE.search(path).groups()
        self.name, self.rate, self.lib = f"plughw:{card},{dev}", rate, lib or _asound()
        self.chunks: list[np.ndarray] = []
        self._pcm = ctypes.c_void_p()
        self._running = False
        self._check(self.lib.snd_pcm_open(ctypes.byref(self._pcm), self.name.encode(), self.CAPTURE, 0))
        # plughw converts whatever the hardware does to 16 kHz mono 16-bit for us.
        self._check(
            self.lib.snd_pcm_set_params(self._pcm, self.S16_LE, self.RW_INTERLEAVED, 1, rate, 1, 200_000)
        )

    def _check(self, code: int) -> None:
        if code < 0:
            raise RuntimeError(f"ALSA {self.name}: {self.lib.snd_strerror(code).decode()}")

    def _loop(self) -> None:
        frames = int(self.rate * self.BLOCK)
        buffer = (ctypes.c_int16 * frames)()
        while self._running:
            n = self.lib.snd_pcm_readi(self._pcm, buffer, frames)
            if n < 0:  # overrun or suspend: recover and keep going
                self._check(self.lib.snd_pcm_recover(self._pcm, n, 1))
                continue
            self.chunks.append(np.frombuffer(buffer, np.int16, count=n).astype(np.float32) / 32768)

    def __enter__(self):
        self._running = True
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *exc):
        self._running = False
        self._thread.join()
        self.lib.snd_pcm_close(self._pcm)

    def audio(self) -> np.ndarray:
        return np.concatenate(self.chunks) if self.chunks else np.zeros(0, np.float32)


def _record_alsa(device: str | None) -> tuple[np.ndarray, int]:
    path = device or alsa_capture_devices()[0]
    capture = AlsaCapture(path)  # open before the prompt, so a permission problem shows up at once
    _prompt("Press Enter to talk ")
    with capture:
        _prompt("● recording, Enter to stop ")
    return capture.audio(), capture.rate


# ---------------------------------------------------------------- recording


def record(device: int | str | None = None, backend: str = "auto") -> tuple[np.ndarray, int]:
    """Push-to-talk: Enter starts the recording, Enter again stops it. Returns (mono audio, sample rate).

    ``backend`` is "alsa" (read a local sound card directly, e.g. ``device="/dev/snd/pcmC0D0c"``),
    "sounddevice" (PortAudio, through PulseAudio on Linux; ``device`` is a name or index), or
    "auto": ALSA when this machine has a sound card with a microphone, else sounddevice.
    """
    if backend == "auto":
        backend = "alsa" if sys.platform == "linux" and alsa_capture_devices() else "sounddevice"
    if backend == "alsa":
        return _record_alsa(device if isinstance(device, str) else None)
    try:
        import sounddevice as sd
    except OSError as error:  # the pip wheel does not bundle PortAudio on Linux
        raise RuntimeError(f"{error}: sudo apt install libportaudio2 libasound2-plugins") from None
    except Exception as error:  # sounddevice.PortAudioError, raised while importing
        if "PulseAudio" not in str(error):
            raise
        raise RuntimeError(f"{error}\n{NO_AUDIO_SERVER}") from None

    rate = int(sd.query_devices(device, "input")["default_samplerate"])
    chunks = []
    stream = sd.InputStream(
        samplerate=rate,
        device=device,
        channels=1,
        dtype="float32",
        callback=lambda data, *_: chunks.append(data.copy()),
    )
    _prompt("Press Enter to talk ")
    with stream:
        _prompt("● recording, Enter to stop ")
    return (np.concatenate(chunks)[:, 0] if chunks else np.zeros(0, np.float32)), rate


def listen(
    device: int | str | None = None,
    language: str | None = "en",
    keywords: list[str] | None = None,
    backend: str = "auto",
) -> str:
    """Wait for one spoken command and return its transcript. Asks again if it hears no speech."""
    while True:
        audio, rate = record(device, backend)
        text = transcribe(audio, rate, language, keywords)
        if text:
            print(f"heard: {text}", file=sys.stderr)
            return text
        print("(no speech)", file=sys.stderr)


def main() -> None:
    try:
        while True:
            print(listen(), flush=True)  # the transcript, alone on its line
    except (KeyboardInterrupt, EOFError, BrokenPipeError):
        print(file=sys.stderr)


if __name__ == "__main__":
    main()
