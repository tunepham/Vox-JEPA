import ctypes
import sys
import types

import numpy as np
import pytest

from voxjepa import stt


class FakeWhistle:
    def __init__(self, text):
        self.text, self.calls = text, []

    def transcribe(self, audio, language=None, keywords=None):
        self.calls.append((audio, language, keywords))
        return {"text": self.text}


class FakeInputStream:
    """Delivers one 0.1 s block of audio while the stream is open."""

    def __init__(self, samplerate, callback, **kwargs):
        self.samplerate, self.callback = samplerate, callback

    def __enter__(self):
        self.callback(np.full((self.samplerate // 10, 1), 0.5, np.float32), None, None, None)

    def __exit__(self, *exc):
        pass


@pytest.fixture
def whistle(monkeypatch):
    model = FakeWhistle(" pick up the red cup ")
    monkeypatch.setattr(stt, "_model", lambda: model)
    return model


@pytest.fixture
def microphone(monkeypatch):
    sd = types.SimpleNamespace(
        query_devices=lambda device, kind: {"default_samplerate": 48000.0}, InputStream=FakeInputStream
    )
    monkeypatch.setitem(sys.modules, "sounddevice", sd)
    monkeypatch.setattr(stt, "_prompt", lambda message: None)
    monkeypatch.setattr(stt, "alsa_capture_devices", list)  # no sound card: use sounddevice


def test_transcribe_resamples_to_16k_and_strips(whistle):
    assert stt.transcribe(np.zeros(48000), 48000, keywords=["cup"]) == "pick up the red cup"
    audio, language, keywords = whistle.calls[0]
    assert len(audio) == stt.SAMPLE_RATE and audio.dtype == np.float32
    assert (language, keywords) == ("en", ["cup"])


def test_transcribe_skips_the_model_for_empty_audio(whistle):
    assert stt.transcribe(np.zeros(0), 16000) == ""
    assert not whistle.calls


def test_record_returns_mono_audio_at_the_device_rate(microphone):
    audio, rate = stt.record()
    assert rate == 48000 and audio.shape == (4800,)


def test_listen_asks_again_until_it_hears_speech(whistle, microphone):
    texts = iter(["", "open the gripper"])
    whistle.transcribe = lambda *a, **k: {"text": next(texts)}
    assert stt.listen() == "open the gripper"


def test_main_prints_only_transcripts_on_stdout(monkeypatch, capsys):
    texts = iter(["pick up the red cup", "grab the bottle"])

    def listen():
        try:
            return next(texts)
        except StopIteration:
            raise EOFError from None

    monkeypatch.setattr(stt, "listen", listen)
    stt.main()
    assert capsys.readouterr().out == "pick up the red cup\ngrab the bottle\n"


def test_prompt_raises_eof_when_stdin_closes(monkeypatch, capsys):
    monkeypatch.setattr(sys, "stdin", types.SimpleNamespace(readline=lambda: ""))
    with pytest.raises(EOFError):
        stt._prompt("Press Enter ")
    assert capsys.readouterr() == ("", "Press Enter ")


def test_record_explains_an_unreachable_audio_server(monkeypatch):
    class PortAudioError(Exception):
        pass

    def failing_import(name, *args, **kwargs):
        if name == "sounddevice":
            raise PortAudioError(
                "Error initializing PortAudio: 'PulseAudio_Initialize: Can't connect to server'"
            )
        return real_import(name, *args, **kwargs)

    import builtins

    real_import = builtins.__import__
    monkeypatch.delitem(sys.modules, "sounddevice", raising=False)
    monkeypatch.setattr(builtins, "__import__", failing_import)
    with pytest.raises(RuntimeError, match="wsl --shutdown"):
        stt.record(backend="sounddevice")


class FakeAsound:
    """libasound stand-in: every read returns a full block of samples at half scale."""

    def __init__(self):
        self.opened, self.params, self.closed, self.reads = None, None, False, 0

    def snd_pcm_open(self, pcm, name, stream, mode):
        self.opened = (name, stream)
        return 0

    def snd_pcm_set_params(self, pcm, fmt, access, channels, rate, resample, latency):
        self.params = (fmt, access, channels, rate)
        return 0

    def snd_pcm_readi(self, pcm, buffer, frames):
        self.reads += 1
        if self.reads == 2:
            return -32  # -EPIPE, an overrun: must be recovered, not recorded
        ctypes.memmove(buffer, (ctypes.c_int16 * frames)(*([16384] * frames)), frames * 2)
        return frames

    def snd_pcm_recover(self, pcm, err, silent):
        return 0

    def snd_pcm_close(self, pcm):
        self.closed = True

    def snd_strerror(self, code):
        return b"fake error"


def test_alsa_capture_records_16k_mono_float(monkeypatch):
    monkeypatch.setattr(stt.os, "access", lambda path, mode: True)
    lib = FakeAsound()
    capture = stt.AlsaCapture("/dev/snd/pcmC1D0c", lib=lib)
    with capture:
        while lib.reads < 4:
            pass
    audio = capture.audio()
    assert lib.opened == (b"plughw:1,0", 1)
    assert lib.params == (2, 3, 1, 16000)
    assert lib.closed and audio.dtype == np.float32
    assert len(audio) % 800 == 0 and len(audio) >= 3 * 800 and np.allclose(audio, 0.5)


def test_alsa_capture_explains_missing_permission(monkeypatch):
    monkeypatch.setattr(stt.os, "access", lambda path, mode: False)
    with pytest.raises(RuntimeError, match="usermod -aG audio"):
        stt.AlsaCapture("/dev/snd/pcmC0D0c", lib=FakeAsound())


def test_record_prefers_a_local_sound_card(monkeypatch):
    monkeypatch.setattr(stt, "alsa_capture_devices", lambda: ["/dev/snd/pcmC0D0c"])
    monkeypatch.setattr(stt, "_record_alsa", lambda device: ("alsa", device))
    monkeypatch.setattr(stt.sys, "platform", "linux")
    assert stt.record() == ("alsa", None)
    assert stt.record("/dev/snd/pcmC0D0c") == ("alsa", "/dev/snd/pcmC0D0c")
