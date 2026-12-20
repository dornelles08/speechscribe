"""Integracao REAL com o servidor Vox (opt-in, nunca roda na suite padrao).

Ative com:
    SPEECHSCRIBE_INTEGRATION=1 \
    TRANSCRIPTION_API_URL=http://desktop:8000/v1 \
    TRANSCRIPTION_API_KEY=<chave do Vox> \
    TRANSCRIPTION_MODEL=whisper-large-v3-turbo \
    SPEECHSCRIBE_TEST_WAV=/caminho/fala.wav \
    uv run pytest tests/test_remote_integration.py -q

O WAV e uma fala real (primeiros 10 s). Readiness usa so /health.
"""

from __future__ import annotations

import os
import wave
from pathlib import Path

import numpy as np
import pytest

from speechscribe.providers.remote import RemoteTranscriptionProvider

ENABLED = os.environ.get("SPEECHSCRIBE_INTEGRATION") == "1"
URL = os.environ.get("TRANSCRIPTION_API_URL", "")
KEY = os.environ.get("TRANSCRIPTION_API_KEY", "")
MODEL = os.environ.get("TRANSCRIPTION_MODEL", "whisper-large-v3-turbo")
WAV = os.environ.get("SPEECHSCRIBE_TEST_WAV", "")

pytestmark = pytest.mark.skipif(
    not (ENABLED and URL and KEY and WAV and Path(WAV).exists()),
    reason="integracao remota nao habilitada (SPEECHSCRIBE_INTEGRATION=1 + env + SPEECHSCRIBE_TEST_WAV)",
)


def _load_first_seconds(path: str, seconds: float = 10.0) -> np.ndarray:
    with wave.open(path, "rb") as w:
        frames = w.readframes(min(w.getnframes(), int(w.getframerate() * seconds)))
        assert w.getnchannels() == 1 and w.getsampwidth() == 2
    return (np.frombuffer(frames, dtype="<i2").astype(np.float32) / 32768.0)


def test_remote_provider_against_real_server():
    provider = RemoteTranscriptionProvider(URL, MODEL, KEY, timeout=120.0)
    info = provider.prepare()
    assert info.kind == "remote"
    assert info.model == MODEL
    text = provider.transcribe(
        _load_first_seconds(WAV),
        language=os.environ.get("SPEECHSCRIBE_TEST_LANG", "pt"),
    )
    assert isinstance(text, str)
    assert text.strip(), "esperado texto da fala de teste"
    provider.close()
