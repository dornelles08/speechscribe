"""Provedor remoto com cliente fake no formato da SDK OpenAI (sem rede)."""

from __future__ import annotations

import io
import wave
from types import SimpleNamespace

import numpy as np
import pytest

from speechscribe.providers import create_provider
from speechscribe.providers.base import (
    ConfigurationError,
    InvalidAudioError,
    ProviderAuthError,
    ProviderCancelledError,
    ProviderTimeoutError,
    ProviderUnavailableError,
    TranscriptionFailedError,
)
from speechscribe.providers.remote import RemoteTranscriptionProvider

KEY = "segredo-de-teste"
NONZERO = np.full(16000, 0.1, np.float32)


class FakeAPIError(Exception):
    def __init__(self, message="erro fake", status_code=None, code=None):
        super().__init__(message)
        self.status_code = status_code
        self.code = code


class AuthenticationError(FakeAPIError):
    def __init__(self):
        super().__init__("bad key", status_code=401, code="invalid_api_key")


class APITimeoutError(Exception):
    pass


class APIConnectionError(Exception):
    pass


class FakeModels:
    def __init__(self, client):
        self._client = client
        self.list_calls = 0

    def list(self):
        self.list_calls += 1
        if self._client.models_exc is not None:
            raise self._client.models_exc
        return SimpleNamespace(data=[SimpleNamespace(id=i) for i in self._client.model_ids])


class FakeTranscriptions:
    def __init__(self, client):
        self._client = client

    def create(self, **kwargs):
        self._client.create_kwargs = kwargs
        if self._client.create_exc is not None:
            raise self._client.create_exc
        return SimpleNamespace(text=self._client.result_text)


class FakeClient:
    def __init__(self, model_ids=("whisper-large-v3-turbo",), result_text=" ola ",
                 models_exc=None, create_exc=None):
        self.model_ids = model_ids
        self.result_text = result_text
        self.models_exc, self.create_exc = models_exc, create_exc
        self.models = FakeModels(self)
        self.audio = SimpleNamespace(transcriptions=FakeTranscriptions(self))
        self.create_kwargs = None
        self.closed = False
        self.with_options_timeout = None

    def with_options(self, timeout=None):
        self.with_options_timeout = timeout
        return self

    def close(self):
        self.closed = True


def health_ok(url, timeout, api_key=None):
    return 200, {"data": [{"id": "whisper-large-v3-turbo"}]}


def make_provider(client=None, **kwargs):
    client = client or FakeClient()
    captured = {}

    def factory(api_key, base_url, timeout):
        captured.update(api_key=api_key, base_url=base_url, timeout=timeout)
        return client

    prov = RemoteTranscriptionProvider(
        kwargs.pop("base_url", "http://desktop:8000/v1"),
        kwargs.pop("model", "whisper-large-v3-turbo"),
        kwargs.pop("api_key", KEY),
        kwargs.pop("timeout", 120.0),
        client_factory=factory,
        health_fetcher=kwargs.pop("health_fetcher", health_ok),
        **kwargs,
    )
    return prov, client, captured


def test_prepare_checks_health_only_and_normalizes_url():
    prov, client, captured = make_provider(
        base_url="http://user:pass@desktop:8000/v1/audio/transcriptions/")
    info = prov.prepare()
    assert captured["base_url"] == "http://desktop:8000/v1"
    assert captured["api_key"] == KEY
    assert captured["timeout"] == 120.0
    assert info.kind == "remote" and info.supports_partials is False
    assert info.detail == "http://desktop:8000/v1"
    assert client.models.list_calls == 0  # readiness usa fetcher HTTP direto, nao o SDK


def test_prepare_model_not_in_list_is_configuration_error():
    def models_without_configured(url, timeout, api_key=None):
        return 200, {"data": [{"id": "outro-modelo"}]}

    prov, _, _ = make_provider(health_fetcher=models_without_configured)
    with pytest.raises(ConfigurationError) as excinfo:
        prov.prepare()
    assert "whisper-large-v3-turbo" in str(excinfo.value)


def test_prepare_health_connection_failure_is_unavailable():
    def refused(url, timeout, api_key=None):
        raise OSError("connection refused")

    prov, _, _ = make_provider(health_fetcher=refused)
    with pytest.raises(ProviderUnavailableError) as excinfo:
        prov.prepare()
    assert "desktop" in str(excinfo.value) and KEY not in str(excinfo.value)


def test_prepare_hits_v1_models_with_auth():
    # /v1/models e consultado via health fetcher com cabecalho Authorization
    calls = {}

    def models_with_auth(url, timeout, api_key=None):
        calls["url"] = url
        calls["api_key"] = api_key
        return 200, {"data": [{"id": "whisper-large-v3-turbo"}]}

    prov, _, _ = make_provider(health_fetcher=models_with_auth)
    prov.prepare()
    assert calls["url"] == "http://desktop:8000/v1/models"
    assert calls["api_key"] == KEY


def test_prepare_v1_models_auth_error_is_provider_auth_error():
    def models_401(url, timeout, api_key=None):
        return 401, {}

    prov, _, _ = make_provider(health_fetcher=models_401)
    with pytest.raises(ProviderAuthError) as excinfo:
        prov.prepare()
    assert "autenticacao" in str(excinfo.value)


def test_prepare_health_model_mismatch_is_configuration_error():
    def other_model(url, timeout, api_key=None):
        return 200, {"data": [{"id": "whisper-large-v3"}]}

    prov, _, _ = make_provider(health_fetcher=other_model)
    with pytest.raises(ConfigurationError) as excinfo:
        prov.prepare()
    assert "whisper-large-v3-turbo" in str(excinfo.value)
    assert "whisper-large-v3" in str(excinfo.value)


def test_transcribe_sends_wav_and_parses_text():
    prov, client, _ = make_provider()
    prov.prepare()
    assert prov.transcribe(NONZERO, language="pt-BR") == "ola"
    kw = client.create_kwargs
    assert kw["model"] == "whisper-large-v3-turbo"
    assert kw["language"] == "pt"
    assert kw["response_format"] == "json"
    filename, payload, content_type = kw["file"]
    assert filename.endswith(".wav") and content_type == "audio/wav"
    with wave.open(io.BytesIO(payload), "rb") as w:
        assert w.getframerate() == 16000 and w.getnchannels() == 1
        assert w.getnframes() == 16000


def test_transcribe_without_language_omits_param():
    prov, client, _ = make_provider()
    prov.prepare()
    prov.transcribe(NONZERO, language="")
    assert "language" not in client.create_kwargs


def test_silence_returns_empty_without_request():
    prov, client, _ = make_provider()
    prov.prepare()
    assert prov.transcribe(np.zeros(16000, np.float32), language="pt") == ""
    assert client.create_kwargs is None


@pytest.mark.parametrize("bad", [np.array([], np.float32),
                                 np.array([np.inf], np.float32)])
def test_invalid_audio(bad):
    prov, _, _ = make_provider()
    with pytest.raises(InvalidAudioError):
        prov.transcribe(bad, language="pt")


@pytest.mark.parametrize("exc,expected,retryable", [
    (AuthenticationError(), ProviderAuthError, False),
    (FakeAPIError(status_code=400, code="invalid_audio"), InvalidAudioError, False),
    (FakeAPIError(status_code=404, code="model_not_found"), ConfigurationError, False),
    (FakeAPIError(status_code=429, code="quota_exceeded"), TranscriptionFailedError, True),
    (FakeAPIError(status_code=503, code="model_busy"), TranscriptionFailedError, True),
    (FakeAPIError(status_code=503, code="model_not_ready"), ProviderUnavailableError, True),
    (FakeAPIError(status_code=500, code="internal_error"), TranscriptionFailedError, True),
    (APITimeoutError(), ProviderTimeoutError, True),
    (APIConnectionError(), ProviderUnavailableError, True),
])
def test_error_mapping(exc, expected, retryable):
    prov, _, _ = make_provider(FakeClient(create_exc=exc))
    prov.prepare()
    with pytest.raises(expected) as excinfo:
        prov.transcribe(NONZERO, language="pt")
    assert excinfo.value.retryable is retryable
    assert KEY not in str(excinfo.value)


def test_cancel_blocks_until_cleared():
    prov, client, _ = make_provider()
    prov.prepare()
    prov.request_cancel()
    with pytest.raises(ProviderCancelledError):
        prov.transcribe(NONZERO, language="pt")
    assert client.create_kwargs is None
    prov.clear_cancel()
    assert prov.transcribe(NONZERO, language="pt") == "ola"


def test_missing_key_and_bad_url_and_bad_timeout_are_configuration_errors():
    with pytest.raises(ConfigurationError):
        RemoteTranscriptionProvider("http://desktop:8000/v1", "m", "")
    with pytest.raises(ConfigurationError):
        RemoteTranscriptionProvider("ftp://desktop:8000/v1", "m", KEY)
    with pytest.raises(ConfigurationError):
        RemoteTranscriptionProvider("http://desktop:8000/v1", "m", KEY, timeout="abc")
    with pytest.raises(ConfigurationError):
        RemoteTranscriptionProvider("http://desktop:8000/v1", "", KEY)


def test_no_silent_fallback_to_local():
    local_calls = []

    def local_factory(*args):
        local_calls.append(args)
        raise AssertionError("motor local nao deveria ser acionado")

    client = FakeClient(create_exc=FakeAPIError(status_code=503, code="model_busy"))
    prov = create_provider(
        {"provider": "remote", "remote_api_url": "http://desktop:8000/v1",
         "remote_model": "whisper-large-v3-turbo", "api_key": KEY,
         "remote_timeout_s": 120.0},
        local_engine_factory=local_factory,
        remote_client_factory=lambda *a: client,
    )
    # health sem rede neste teste: injeta fetcher ok apos construcao
    prov._health_fetcher = health_ok
    prov.prepare()
    with pytest.raises(TranscriptionFailedError):
        prov.transcribe(NONZERO, language="pt")
    assert local_calls == []
