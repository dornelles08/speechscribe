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

__all__ = [
    "ConfigurationError",
    "InvalidAudioError",
    "ProviderAuthError",
    "ProviderCancelledError",
    "ProviderInfo",
    "ProviderTimeoutError",
    "ProviderUnavailableError",
    "TranscriptionFailedError",
    "TranscriptionProviderError",
    "create_provider",
]
