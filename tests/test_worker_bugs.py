"""Regressao dos bugs de Worker/Stt/Session corrigidos antes dos providers."""

from __future__ import annotations

import json

import numpy as np
import pytest

from speechscribe import worker as worker_mod
from speechscribe.session import Session
from speechscribe.worker import Stt, Worker


class FakeTranscriber:
    instances = []

    def __init__(self, size="tiny", lang="pt", device="auto", compute="auto",
                 threads=None, beam=1):
        self.args = (size, lang, device, compute, threads, beam)
        FakeTranscriber.instances.append(self)

    def transcribe(self, audio):
        raise RuntimeError("boom")


@pytest.fixture(autouse=True)
def _fake_transcriber(monkeypatch):
    FakeTranscriber.instances = []
    monkeypatch.setattr(worker_mod, "Transcriber", FakeTranscriber)


def test_load_model_while_busy_is_deferred_not_dropped(qapp):
    stt = Stt("tiny", "pt")
    stt._busy = True
    stt.load_model("base")  # nao pode sumir em silencio
    assert stt.model_size == "tiny"
    assert stt._pending_load is not None

    stt._busy = False
    stt._drain()
    assert stt.model_size == "base"
    assert stt._pending_load is None
    assert FakeTranscriber.instances[-1].args[0] == "base"


def test_reload_failure_keeps_current_model_and_resyncs(qapp, monkeypatch):
    stt = Stt("tiny", "pt")
    stt._stt = FakeTranscriber("tiny", "pt")
    seen_ready, seen_error = [], []
    stt.ready.connect(seen_ready.append)
    stt.error.connect(seen_error.append)

    def failing(size, *a, **kw):
        raise RuntimeError("sem rede")

    monkeypatch.setattr(worker_mod, "Transcriber", failing)
    stt.reload_params("base", "pt", "auto", "auto", None, 1)
    assert stt.model_size == "tiny"
    assert seen_ready == ["tiny"]  # UI volta ao modelo vigente, nao trava desabilitada
    assert seen_error and "base" not in seen_error[0]


def test_commit_error_emits_segment_error_and_still_commits_done(qapp):
    stt = Stt("tiny", "pt")
    stt._stt = FakeTranscriber("tiny", "pt")
    seg_errors, errors, segments, done = [], [], [], []
    stt.segment_error.connect(seg_errors.append)
    stt.error.connect(errors.append)
    stt.segment_ready.connect(lambda *a: segments.append(a))
    stt.commit_done.connect(done.append)

    stt.submit_commit(7, 1, np.zeros(16000, np.float32), 0.0, 1.0)
    stt._drain()

    assert len(seg_errors) == 1 and "boom" in seg_errors[0]
    assert errors == []  # nao-fatal: nao vira pill de erro fatal
    assert segments == [(1, "", 0.0, 1.0)]
    assert done == [7]  # finalizacao preservada mesmo com trecho perdido


def test_worker_uses_configured_silence_and_max_segment(qapp):
    w = Worker(model="tiny", silence_end=1.3, max_segment_s=33.0)
    w.open_mic = False
    w.setup()
    assert w.det.end_silence == 1.3
    assert w.det.max_seconds == 33.0
    w.shutdown()


def test_worker_mic_failure_does_not_emit_ready(qapp, monkeypatch):
    def raising_mic(device=None):
        raise SystemExit("sem microfone")

    monkeypatch.setattr(worker_mod.vc, "Mic", raising_mic)
    w = Worker(model="tiny")
    ready, errors = [], []
    w.ready.connect(ready.append)
    w.error.connect(errors.append)
    w.setup()
    assert errors == ["sem microfone"]
    assert ready == []  # GRAVAR nao pode habilitar sem microfone


def test_session_records_segment_failures(qapp, tmp_path):
    w = Worker(model="tiny")
    session = Session(tmp_path, "tiny", "pt")
    session.open()
    w.session = session
    w._on_segment_error("boom")
    paths = session.close()
    assert paths["falhas"] == 1
    data = json.loads(open(paths["json"], encoding="utf-8").read())
    assert data["falhas_transcricao"] == 1
