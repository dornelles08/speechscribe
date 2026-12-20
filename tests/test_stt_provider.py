"""Stt + provedores: parciais por capability, selftest remoto so health, check."""

from __future__ import annotations

import numpy as np

from speechscribe.providers.base import ProviderInfo
from speechscribe.worker import Stt

NONZERO = np.full(16000, 0.1, np.float32)


class FakeProvider:
    def __init__(self, kind="local", model="tiny", supports_partials=True):
        self.info = ProviderInfo(kind, model, "fake", supports_partials)
        self.supports_partials = supports_partials
        self.supports_streaming = False
        self.transcribe_calls = 0
        self.check_calls = 0

    def prepare(self):
        return self.info

    def check(self):
        self.check_calls += 1
        return self.info

    def transcribe(self, audio, *, language):
        self.transcribe_calls += 1
        return "texto fake"

    def request_cancel(self):
        pass

    def clear_cancel(self):
        pass

    def close(self):
        pass


def make_stt(kind, model, supports_partials=True):
    provider = FakeProvider(kind, model, supports_partials)

    def factory(snapshot):
        return provider

    snap = {"provider": kind, "lang": "pt",
            "model": "tiny", "remote_model": "whisper-large-v3-turbo"}
    return Stt(snap, provider_factory=factory), provider


def test_start_emits_ready_and_provider_info(qapp):
    stt, _ = make_stt("remote", "whisper-large-v3-turbo", supports_partials=False)
    ready, infos = [], []
    stt.ready.connect(ready.append)
    stt.provider_ready.connect(infos.append)
    stt.start()
    assert ready == ["whisper-large-v3-turbo"]
    assert infos and infos[0]["kind"] == "remote"
    assert infos[0]["supports_partials"] is False
    assert stt.is_ready() and stt.model_size == "whisper-large-v3-turbo"
    stt.shutdown()


def test_remote_partial_is_dropped_local_partial_flows(qapp):
    remote, rprov = make_stt("remote", "whisper-large-v3-turbo", supports_partials=False)
    remote.start()
    partials = []
    remote.partial_ready.connect(lambda seg, txt: partials.append(txt))
    remote.submit_partial(1, NONZERO)
    remote._drain()
    assert partials == [] and rprov.transcribe_calls == 0
    remote.shutdown()

    local, lprov = make_stt("local", "tiny", supports_partials=True)
    local.start()
    local.partial_ready.connect(lambda seg, txt: partials.append(txt))
    local.submit_partial(1, NONZERO)
    local._drain()
    assert partials == ["texto fake"] and lprov.transcribe_calls == 1
    local.shutdown()


def test_remote_selftest_uses_health_check_not_transcription(qapp):
    stt, prov = make_stt("remote", "whisper-large-v3-turbo", supports_partials=False)
    stt.start()
    done = []
    stt.selftest_done.connect(lambda: done.append(True))
    stt.transcribe_selftest()
    assert done == [True]
    assert prov.check_calls == 1
    assert prov.transcribe_calls == 0
    stt.shutdown()


def test_check_provider_reports_connection(qapp):
    stt, _ = make_stt("remote", "whisper-large-v3-turbo", supports_partials=False)
    stt.start()
    results = []
    stt.connection_checked.connect(lambda ok, msg: results.append((ok, msg)))
    stt.check_provider()
    assert results == [(True, "whisper-large-v3-turbo")]
    stt.shutdown()
