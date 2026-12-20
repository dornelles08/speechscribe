"""Provedor remoto: API de transcricao OpenAI-compativel (Vox).

Contrato (verificado por spike contra o servidor Vox local):
- POST {base}/audio/transcriptions multipart (file, model, language,
  response_format=json) -> {"text": ...}; SDK oficial ``openai``.
- GET /v1/models com Authorization Bearer (200 ok com lista de modelos)
  — e so esse endpoint que usamos para readiness/modelo; verificamos se
  o modelo configurado esta na lista de modelos carregados no servidor.
- Erros no envelope OpenAI {error:{code,message}}: 401 invalid_api_key,
  404 model_not_found, 400 invalid_audio, 429 quota_exceeded,
  503 model_busy|model_not_ready|gpu_out_of_memory.

Sem fallback: qualquer falha vira erro tipado para a UI; o motor local
nunca e acionado por este provedor.
"""

from __future__ import annotations

import json
import logging
import threading
import urllib.error
import urllib.request
from urllib.parse import urlsplit

import numpy as np

from .audio import CONTENT_TYPE, FILENAME, encode_wav_pcm16
from .base import (
    ConfigurationError,
    InvalidAudioError,
    ProviderAuthError,
    ProviderCancelledError,
    ProviderInfo,
    ProviderTimeoutError,
    ProviderUnavailableError,
    TranscriptionFailedError,
    TranscriptionProviderError,
    is_silence,
    validate_audio,
)

logger = logging.getLogger("speechscribe.providers.remote")

HEALTH_TIMEOUT_S = 5.0
MODEL_ALIAS = "whisper-1"


def normalize_base_url(url: str) -> str:
    """Valida/normaliza a base_url (termina em /v1; descarta credenciais/query)."""
    raw = (url or "").strip()
    parts = urlsplit(raw)
    if parts.scheme not in ("http", "https") or not parts.hostname:
        raise ConfigurationError(
            "URL do servidor remoto invalida: use http(s)://host[:porta]/v1 "
            f"(ex.: http://desktop:8000/v1). Recebido: {raw!r}"
        )
    hostport = parts.hostname
    if parts.port:
        hostport = f"{hostport}:{parts.port}"
    path = parts.path.rstrip("/")
    for suffix in ("/audio/transcriptions", "/audio/translations"):
        if path.endswith(suffix):
            path = path[: -len(suffix)]
            break
    return f"{parts.scheme}://{hostport}{path}"


def _default_health_fetcher(url: str, timeout: float, *, api_key: str | None = None):
    headers = {"Accept": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(url, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310 - URL do usuario
            return resp.status, json.loads(resp.read().decode("utf-8", "replace") or "{}")
    except urllib.error.HTTPError as e:
        try:
            body = json.loads(e.read().decode("utf-8", "replace") or "{}")
        except Exception:  # noqa: BLE001
            body = {}
        return e.code, body


def _default_client_factory(api_key, base_url, timeout):
    from openai import OpenAI

    return OpenAI(api_key=api_key, base_url=base_url, timeout=timeout, max_retries=0)


class RemoteTranscriptionProvider:
    supports_partials = False  # MVP: so segmentos fechados (commits)
    supports_streaming = False

    def __init__(self, base_url, model, api_key, timeout=120.0, *,
                 client_factory=None, health_fetcher=None):
        self.base_url = normalize_base_url(base_url)
        self.model = (model or "").strip()
        if not self.model:
            raise ConfigurationError("Modelo remoto nao informado (TRANSCRIPTION_MODEL).")
        self._api_key = (api_key or "").strip()
        if not self._api_key:
            raise ConfigurationError(
                "Chave do servidor remoto nao definida: defina a variavel de "
                "ambiente TRANSCRIPTION_API_KEY (ela nunca e salva na UI/settings)."
            )
        try:
            self.timeout = float(timeout)
        except (TypeError, ValueError) as e:
            raise ConfigurationError(f"Timeout remoto invalido: {timeout!r}") from e
        if not (0 < self.timeout <= 600):
            raise ConfigurationError("Timeout remoto deve estar entre 1 e 600 segundos.")
        self._client_factory = client_factory or _default_client_factory
        self._health_fetcher = health_fetcher or _default_health_fetcher
        self._client = None
        self._cancelled = threading.Event()
        parts = urlsplit(self.base_url)
        self._origin = f"{parts.scheme}://{parts.netloc}"
        self._host = parts.hostname or ""
        self.info = ProviderInfo(
            kind="remote", model=self.model, detail=self.base_url,
            supports_partials=False,
        )

    # ------------------------------------------------------------- erros
    def _map_error(self, exc: Exception) -> TranscriptionProviderError:
        name = type(exc).__name__
        status = getattr(exc, "status_code", None)
        code = getattr(exc, "code", None)
        code = str(code) if code else None
        if isinstance(exc, TranscriptionProviderError):
            return exc
        if name == "APITimeoutError" or isinstance(exc, TimeoutError):
            return ProviderTimeoutError(
                f"Tempo limite de {self.timeout:.0f}s excedido aguardando o "
                f"servidor remoto {self._host}.", status_code=status, code=code)
        if "Connection" in name or isinstance(exc, (ConnectionError, OSError)):
            return ProviderUnavailableError(
                f"Servidor remoto inacessivel em {self._host}: verifique se ele "
                "esta no ar e alcancavel pela Tailscale/rede.", status_code=status, code=code)
        if status in (401, 403):
            return ProviderAuthError(
                f"Falha de autenticacao no servidor remoto (HTTP {status}). "
                "Verifique a variavel TRANSCRIPTION_API_KEY.", status_code=status, code=code)
        if status == 400:
            if code == "invalid_audio":
                return InvalidAudioError(
                    "O servidor remoto recusou o trecho de audio (invalid_audio).",
                    status_code=status, code=code)
            if code == "invalid_language":
                return ConfigurationError(
                    "O servidor recusou o idioma configurado (invalid_language).",
                    status_code=status, code=code)
            return TranscriptionFailedError(
                f"O servidor remoto recusou a solicitacao (HTTP 400, {code or 'invalid_request'}).",
                status_code=status, code=code)
        if status == 404:
            if code == "model_not_found":
                return ConfigurationError(
                    f"Modelo '{self.model}' nao esta carregado no servidor remoto.",
                    status_code=status, code=code)
            return ProviderUnavailableError(
                f"Endpoint nao encontrado em {self.base_url} (HTTP 404). "
                "Confira TRANSCRIPTION_API_URL (deve terminar em /v1).",
                status_code=status, code=code)
        if status == 429:
            return TranscriptionFailedError(
                "Servidor remoto ocupado ou quota excedida (HTTP 429); tente de novo.",
                status_code=status, code=code)
        if status and status >= 500:
            if code == "model_not_ready":
                return ProviderUnavailableError(
                    "Servidor remoto conectado, mas o modelo ainda esta carregando.",
                    status_code=status, code=code)
            detalhe = {
                "model_busy": "servidor ocupado com outra transcricao (model_busy)",
                "gpu_out_of_memory": "GPU do servidor sem memoria (gpu_out_of_memory)",
            }.get(code or "", f"erro interno do servidor (HTTP {status})")
            return TranscriptionFailedError(
                f"Falha no servidor remoto: {detalhe}. Tente de novo.",
                status_code=status, code=code)
        return TranscriptionFailedError(
            f"Falha na transcricao remota ({name}): {exc}", status_code=status, code=code)

    # ------------------------------------------------------------ checks
    def _check_health(self) -> None:
        url = f"{self.base_url}/models"
        try:
            status, body = self._health_fetcher(
                url, min(HEALTH_TIMEOUT_S, self.timeout), api_key=self._api_key
            )
        except Exception as e:  # noqa: BLE001 - qualquer falha de rede e indisponibilidade
            raise ProviderUnavailableError(
                f"Servidor remoto inacessivel em {self._host}: verifique se ele "
                "esta no ar e alcancavel pela Tailscale/rede."
            ) from e
        if status in (401, 403):
            raise ProviderAuthError(
                f"Falha de autenticacao no servidor remoto (HTTP {status}). "
                "Verifique a variavel TRANSCRIPTION_API_KEY.",
                status_code=status,
            )
        if status == 404:
            raise ConfigurationError(
                f"Endpoint /v1/models nao encontrado em {self.base_url}. "
                "Confira TRANSCRIPTION_API_URL (deve terminar em /v1).",
                status_code=status,
            )
        if status != 200:
            raise ProviderUnavailableError(
                f"Servidor remoto respondeu HTTP {status} em /v1/models "
                f"({self.base_url})."
            )
        data = (body or {}).get("data") or []
        model_ids = [m.get("id") for m in data if isinstance(m, dict)]
        if self.model not in model_ids and self.model != MODEL_ALIAS:
            raise ConfigurationError(
                f"Modelo '{self.model}' nao esta carregado no servidor "
                f"{self.base_url} (modelos disponiveis: {model_ids})."
            )

    def check(self) -> ProviderInfo:
        if self._client is None:
            return self.prepare()
        self._check_health()
        return self.info

    def prepare(self) -> ProviderInfo:
        if self._client is None:
            try:
                self._client = self._client_factory(self._api_key, self.base_url, self.timeout)
            except TranscriptionProviderError:
                raise
            except Exception as e:  # noqa: BLE001
                raise self._map_error(e) from e
        self._check_health()
        return self.info

    # -------------------------------------------------------- transcricao
    def transcribe(self, audio: np.ndarray, *, language: str) -> str:
        arr = validate_audio(audio)
        if self._cancelled.is_set():
            raise ProviderCancelledError("Transcricao remota cancelada.")
        if is_silence(arr):
            return ""
        if self._client is None:
            self.prepare()
        wav_bytes = encode_wav_pcm16(arr)
        kwargs = {
            "model": self.model,
            "file": (FILENAME, wav_bytes, CONTENT_TYPE),
            "response_format": "json",
        }
        lang = (language or "").strip().lower().split("-")[0]
        if lang:
            kwargs["language"] = lang
        try:
            result = self._client.audio.transcriptions.create(**kwargs)
        except Exception as e:  # noqa: BLE001 - mapeado para erro tipado
            raise self._map_error(e) from e
        if self._cancelled.is_set():
            raise ProviderCancelledError("Transcricao remota cancelada.")
        text = result if isinstance(result, str) else getattr(result, "text", "")
        return (text or "").strip()

    def request_cancel(self) -> None:
        self._cancelled.set()

    def clear_cancel(self) -> None:
        self._cancelled.clear()

    def close(self) -> None:
        if self._client is not None:
            try:
                self._client.close()
            except Exception:  # noqa: BLE001
                pass
            self._client = None
