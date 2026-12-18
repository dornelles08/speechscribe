"""Transcriber proprio: parametros explicitos (sem vazar WHISPER_* do ambiente)."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from speechscribe import transcriber as tr_mod
from speechscribe.transcriber import Transcriber


class FakeWhisperModel:
    last = None

    def __init__(self, size, device=None, compute_type=None, **kwargs):
        self.size, self.device, self.compute_type = size, device, compute_type
        self.kwargs = kwargs
        self.calls = []
        FakeWhisperModel.last = self

    def transcribe(self, audio, **kwargs):
        self.calls.append(kwargs)
        return iter([SimpleNamespace(text=" ola ")]), None


@pytest.fixture(autouse=True)
def _fake_whisper(monkeypatch):
    # vcommon importa WhisperModel de faster_whisper a cada construcao.
    monkeypatch.setattr("faster_whisper.WhisperModel", FakeWhisperModel)


def test_threads_default_ignores_env(monkeypatch):
    monkeypatch.setattr(tr_mod, "default_whisper_threads", lambda: 4)
    monkeypatch.setenv("WHISPER_THREADS", "9")
    Transcriber("tiny", "pt", threads=None, beam=1)
    assert FakeWhisperModel.last.kwargs["cpu_threads"] == 4


def test_transcribe_language_override():
    t = Transcriber("tiny", "pt")
    assert t.transcribe(np.zeros(1600, np.float32)) == "ola"
    assert FakeWhisperModel.last.calls[-1]["language"] == "pt"
    assert t.transcribe(np.zeros(1600, np.float32), language="en") == "ola"
    assert FakeWhisperModel.last.calls[-1]["language"] == "en"
