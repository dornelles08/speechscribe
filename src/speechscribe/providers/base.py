"""Contrato dos provedores de transcricao (local/remoto) e erros tipados.

O provedor e isolado da captura: recebe um trecho de audio float32@16kHz
(mesmo formato que o Worker ja produz) e devolve texto. Erros sao tipados
e com mensagem segura para a UI — nunca contem chave de API nem headers.

Streaming (MVP2 do servidor): nao implementado. O seam ja existe nos
sinais do Stt (parcial provisorio vs. segmento confirmado); um provedor
futuro pode declarar supports_streaming=True e alimentar esses sinais
sem tocar captura, sessao ou UI.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Protocol

import numpy as np

SAMPLE_RATE = 16000


@dataclass(frozen=True)
class ProviderInfo:
    """Resumo do provedor ativo para a UI. Nunca carrega segredos."""

    kind: str  # "local" | "remote"
    model: str  # modelo efetivo (local: tamanho; remoto: id publico do servidor)
    detail: str = ""  # local: device/compute; remoto: base_url sanitizada
    supports_partials: bool = True
    supports_streaming: bool = False

    def as_dict(self) -> dict:
        return asdict(self)


class TranscriptionProviderError(Exception):
    """Erro base com mensagem pronta para a UI. ``retryable`` orienta a UX."""

    retryable = False

    def __init__(self, message: str, *, status_code: int | None = None, code: str | None = None):
        super().__init__(message)
        self.status_code = status_code
        self.code = code


class ConfigurationError(TranscriptionProviderError):
    """Configuracao invalida (URL, modelo,timeout, chave ausente)."""


class ProviderUnavailableError(TranscriptionProviderError):
    retryable = True


class ProviderAuthError(TranscriptionProviderError):
    pass


class ProviderTimeoutError(TranscriptionProviderError):
    retryable = True


class ProviderCancelledError(TranscriptionProviderError):
    pass


class InvalidAudioError(TranscriptionProviderError):
    pass


class TranscriptionFailedError(TranscriptionProviderError):
    retryable = True


class TranscriptionProvider(Protocol):
    """Interface estrutural dos provedores (local/remoto).

    ``prepare()`` deve ser chamado uma vez na thread do Stt antes do uso;
    ``transcribe()`` e sincrono e bloqueante (roda so na thread do Stt).
    """

    info: ProviderInfo
    supports_partials: bool
    supports_streaming: bool

    def prepare(self) -> ProviderInfo:
        ...

    def check(self) -> ProviderInfo:
        """Healthcheck sem custo de inferencia (botao testar / selftest remoto)."""
        ...

    def transcribe(self, audio: np.ndarray, *, language: str) -> str:
        ...

    def request_cancel(self) -> None:
        """Pede cancelamento do trabalho atual/pendente (best-effort)."""
        ...

    def clear_cancel(self) -> None:
        ...

    def close(self) -> None:
        ...


def validate_audio(audio) -> np.ndarray:
    """Normaliza/valida um trecho; vazio ou nao-finito e erro do chamador."""
    arr = np.asarray(audio, dtype=np.float32)
    if arr.ndim != 1 or arr.size == 0:
        raise InvalidAudioError("Trecho de audio vazio para transcrever.")
    if not np.isfinite(arr).all():
        raise InvalidAudioError("Trecho de audio invalido (amostras nao finitas).")
    return arr


def is_silence(arr: np.ndarray) -> bool:
    return arr.size == 0 or float(np.max(np.abs(arr))) == 0.0
