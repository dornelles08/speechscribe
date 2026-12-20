"""Provedor local com motor fake (sem baixar modelo)."""

from __future__ import annotations

import numpy as np
import pytest

from speechscribe.providers.base import (
    InvalidAudioError,
    ProviderCancelledError,
    TranscriptionFailedError,
)
from speechscribe.providers.local import LocalTranscriptionProvider


class FakeEngine:
    device, compute = "cuda", "int8_float16"

    def __init__(self, exc=None):
        self.exc = exc
        self.calls = []

    def transcribe(self, audio, language=None):
        self.calls.append((audio, language))
        if self.exc is not None:
            raise self.exc
        return "ola mundo"


def make_provider(engine=None, factory_exc=None):
    seen = {}

    def factory(model, lang, device, compute, threads, beam):
        seen.update(model=model, lang=lang, device=device, compute=compute,
                    threads=threads, beam=beam)
        if factory_exc is not None:
            raise factory_exc
        return engine or FakeEngine()

    prov = LocalTranscriptionProvider(
        "tiny", "pt", "auto", "auto", 4, 1, engine_factory=factory)
    return prov, seen


NONZERO = np.full(16000, 0.1, np.float32)


def test_prepare_loads_engine_and_reports_detail():
    prov, seen = make_provider()
    info = prov.prepare()
    assert info.kind == "local" and info.model == "tiny"
    assert info.detail == "cuda/int8_float16"
    assert info.supports_partials is True
    assert seen == {"model": "tiny", "lang": "pt", "device": "auto",
                    "compute": "auto", "threads": 4, "beam": 1}


def test_transcribe_passes_language():
    engine = FakeEngine()
    prov, _ = make_provider(engine)
    prov.prepare()
    assert prov.transcribe(NONZERO, language="en") == "ola mundo"
    assert engine.calls[0][1] == "en"


def test_silence_returns_empty_without_calling_engine():
    engine = FakeEngine()
    prov, _ = make_provider(engine)
    prov.prepare()
    assert prov.transcribe(np.zeros(16000, np.float32), language="pt") == ""
    assert engine.calls == []


@pytest.mark.parametrize("bad", [np.array([], np.float32),
                                 np.array([np.nan], np.float32),
                                 np.zeros((2, 2), np.float32)])
def test_invalid_audio(bad):
    prov, _ = make_provider()
    prov.prepare()
    with pytest.raises(InvalidAudioError):
        prov.transcribe(bad, language="pt")


def test_engine_error_becomes_transcription_failed():
    prov, _ = make_provider(FakeEngine(exc=RuntimeError("cuda exploded")))
    prov.prepare()
    with pytest.raises(TranscriptionFailedError) as excinfo:
        prov.transcribe(NONZERO, language="pt")
    assert "cuda exploded" in str(excinfo.value)


def test_load_failure_becomes_transcription_failed():
    prov, _ = make_provider(factory_exc=RuntimeError("sem rede"))
    with pytest.raises(TranscriptionFailedError) as excinfo:
        prov.prepare()
    assert "tiny" in str(excinfo.value) and "sem rede" in str(excinfo.value)


def test_cancel_blocks_next_transcribe_until_cleared():
    prov, _ = make_provider()
    prov.prepare()
    prov.request_cancel()
    with pytest.raises(ProviderCancelledError):
        prov.transcribe(NONZERO, language="pt")
    prov.clear_cancel()
    assert prov.transcribe(NONZERO, language="pt") == "ola mundo"
