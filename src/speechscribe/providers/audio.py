"""Codificacao de audio para o provedor remoto (WAV PCM16 em memoria).

Mesmo formato gravado pela Session (.wav 16 kHz mono 16 bits), para o
servidor receber exatamente o que a aplicacao arquiva localmente.
"""

from __future__ import annotations

import io
import wave

import numpy as np

from .base import SAMPLE_RATE

FILENAME = "speechscribe-segment.wav"
CONTENT_TYPE = "audio/wav"


def encode_wav_pcm16(audio: np.ndarray, sample_rate: int = SAMPLE_RATE) -> bytes:
    pcm = (np.clip(np.asarray(audio, dtype=np.float32), -1.0, 1.0) * 32767).astype("<i2")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(sample_rate)
        wav.writeframes(pcm.tobytes())
    return buf.getvalue()
