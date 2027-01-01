"""Speaks text with Kokoro (Apache 2.0), an open voice model that runs on this computer. No key and no outside service."""
from __future__ import annotations

import wave
from pathlib import Path
from typing import Any

import numpy as np

from writer import fetch

ROOT = "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/"
MODEL = ("voice.onnx", ROOT + "kokoro-v1.0.int8.onnx", "6e742170d309016e5891a994e1ce1559c702a2ccd0075e67ef7157974f6406cb")
VOICES = ("voices.bin", ROOT + "voices-v1.0.bin", "bca610b8308e8d99f32e6fe4197e7ec01679264efed0cac9140fe9c29f1fbf7d")
RATE, GAP = 24000, 0.16


def narrate(lines: list[str], out: Path, voice: str = "af_heart", speed: float = 1.08) -> tuple[list[float], list[tuple[float, float, str]]]:
    """Writes the narration. Returns how long each line takes, and every word with its time."""
    from kokoro_onnx import Kokoro
    model: Any = Kokoro(str(fetch(*MODEL)), str(fetch(*VOICES)))
    lang = "en-gb" if voice.startswith("b") else "en-us"
    seconds, words, audio, at = [], [], [], 0.0
    for line in lines:
        sound, rate = model.create(line, voice=voice, speed=speed, lang=lang)
        assert rate == RATE
        length, parts = len(sound) / RATE, line.split()
        weights = [len(model.tokenizer.phonemize(w, lang)) + 1.5 for w in parts]  # longer sounds take longer
        t = at
        for word, weight in zip(parts, weights):
            took = length * weight / sum(weights)
            words.append((t, t + took, word))
            t += took
        audio += [sound, np.zeros(int(GAP * RATE), dtype=np.float32)]
        seconds.append(length + int(GAP * RATE) / RATE)
        at += seconds[-1]
    with wave.open(str(out), "wb") as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(RATE)
        f.writeframes((np.clip(np.concatenate(audio), -1, 1) * 32767).astype("<i2").tobytes())
    return seconds, words
