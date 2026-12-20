"""Provedores de transcricao: local (faster-whisper) e remoto (API Vox/OpenAI)."""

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
)
from .factory import create_provider
from .local import LocalTranscriptionProvider
from .remote import RemoteTranscriptionProvider

__all__ = [
    "ConfigurationError",
    "InvalidAudioError",
    "LocalTranscriptionProvider",
    "ProviderAuthError",
    "ProviderCancelledError",
    "ProviderInfo",
    "ProviderTimeoutError",
    "ProviderUnavailableError",
    "RemoteTranscriptionProvider",
    "TranscriptionFailedError",
    "TranscriptionProviderError",
    "create_provider",
]
