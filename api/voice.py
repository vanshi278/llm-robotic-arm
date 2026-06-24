"""Milestone 4 — Speech-to-Text using LOCAL, offline Whisper (free, no API).

Uses `faster-whisper` (CTranslate2) for transcription and `sounddevice` to
capture the microphone. Both are optional: if they aren't installed, the app
falls back to typed input, so the core system always runs at zero cost.

Push-to-talk model: call `listen_once()` to record a short utterance (silence-
gated) and return the transcribed text.
"""
import sys
import time

from api import config

# Sample rate Whisper expects.
SR = 16000


def voice_available():
    try:
        import sounddevice  # noqa: F401
        import faster_whisper  # noqa: F401
        return True
    except Exception:
        return False


class VoiceListener:
    def __init__(self, model_name=None):
        import numpy as np
        import sounddevice as sd
        from faster_whisper import WhisperModel

        self.np = np
        self.sd = sd
        model_name = model_name or config.WHISPER_MODEL
        print(f"[VOICE] Loading local Whisper model '{model_name}' (first run downloads it)...")
        # int8 on CPU is fast and free; downloads a small model once, then cached.
        self.model = WhisperModel(model_name, device="cpu", compute_type="int8")
        print("[VOICE] Ready.")

    def _record(self, max_seconds=8.0, silence_rms=0.012, silence_hang=1.0):
        """Record until ~1s of trailing silence (or max_seconds)."""
        np, sd = self.np, self.sd
        frames = []
        block = int(SR * 0.1)  # 100 ms blocks
        silent_for = 0.0
        spoke = False
        with sd.InputStream(samplerate=SR, channels=1, dtype="float32") as stream:
            start = time.time()
            while time.time() - start < max_seconds:
                data, _ = stream.read(block)
                mono = data[:, 0]
                frames.append(mono)
                rms = float(np.sqrt(np.mean(mono ** 2)) + 1e-9)
                if rms > silence_rms:
                    spoke, silent_for = True, 0.0
                else:
                    silent_for += 0.1
                if spoke and silent_for >= silence_hang:
                    break
        if not frames:
            return np.zeros(0, dtype="float32")
        return np.concatenate(frames)

    def listen_once(self):
        """Record one utterance and return transcribed text (or '')."""
        audio = self._record()
        if audio.size < SR * 0.3:  # too short / nothing said
            return ""
        segments, _ = self.model.transcribe(audio, language="en", beam_size=1)
        text = " ".join(seg.text for seg in segments).strip()
        return text
