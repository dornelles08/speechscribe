"""Regressao dos bugs de Worker/Stt/Session corrigidos antes dos providers."""

from __future__ import annotations

import json

import numpy as np

from speechscribe import worker as worker_mod
from speechscribe.providers.base import ProviderInfo, TranscriptionProviderError
from speechscribe.session import Session
from speechscribe.worker import Stt, Worker


class FakeProvider:
    def __init__(self, kind="local", model="tiny", supports_partials=True,
                 transcribe_exc=None, prepare_exc=None):
        self.info = ProviderInfo(kind, model, "fake", supports_partials)
        self.supports_partials = supports_partials
        self.supports_streaming = False
        self._transcribe_exc = transcribe_exc
        self._prepare_exc = prepare_exc

    def prepare(self):
        if self._prepare_exc is not None:
            raise self._prepare_exc
        return self.info

    def check(self):
        return self.prepare()

    def transcribe(self, audio, *, language):
        if self._transcribe_exc is not None:
            raise self._transcribe_exc
        return "texto fake"

    def request_cancel(self):
        pass

    def clear_cancel(self):
        pass

    def close(self):
        pass


def factory_from(mapping):
    def factory(snapshot):
        snap = dict(snapshot or {})
        kind = snap.get("provider") or "local"
        model = snap.get("remote_model") if kind == "remote" else snap.get("model", "tiny")
        return mapping(kind, model, snap)

    return factory


LOCAL_SNAP = {"provider": "local", "model": "tiny", "lang": "pt"}
REMOTE_SNAP = {"provider": "remote", "remote_model": "whisper-large-v3-turbo", "lang": "pt"}


def test_load_provider_while_busy_is_deferred_not_dropped(qapp):
    factory = factory_from(lambda kind, model, snap: FakeProvider(kind, model))
    stt = Stt(LOCAL_SNAP, provider_factory=factory)
    stt.start()
    seen = []
    stt.provider_ready.connect(lambda info: seen.append(info["kind"]))

    stt._busy = True
    stt.load_provider(REMOTE_SNAP)  # nao pode sumir em silencio
    assert stt.provider_kind == "local"
    assert stt._pending_provider is not None

    stt._busy = False
    stt._drain()
    assert stt.provider_kind == "remote"
    assert stt.model_size == "whisper-large-v3-turbo"
    assert stt._pending_provider is None
    assert seen == ["remote"]
    stt.shutdown()


def test_load_provider_failure_keeps_current_and_resyncs(qapp):
    def mapping(kind, model, snap):
        if kind == "remote":
            return FakeProvider(kind, model, prepare_exc=TranscriptionProviderError(
                "Falha de autenticacao no servidor remoto (HTTP 401)."))
        return FakeProvider(kind, model)

    stt = Stt(LOCAL_SNAP, provider_factory=factory_from(mapping))
    stt.start()
    seen_ready, seen_errors = [], []
    stt.provider_ready.connect(seen_ready.append)
    stt.error.connect(seen_errors.append)

    stt.load_provider(REMOTE_SNAP)
    assert stt.provider_kind == "local"  # provedor anterior preservado e sinalizado
    assert stt.model_size == "tiny"
    assert seen_ready[-1]["kind"] == "local"  # UI ressincroniza com o vigente
    assert seen_errors and "autenticacao" in seen_errors[0]
    stt.shutdown()


def test_commit_error_emits_segment_error_and_still_commits_done(qapp):
    factory = factory_from(
        lambda kind, model, snap: FakeProvider(
            kind, model, transcribe_exc=RuntimeError("boom")))
    stt = Stt(LOCAL_SNAP, provider_factory=factory)
    stt.start()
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
    stt.shutdown()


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
