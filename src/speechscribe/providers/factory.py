"""Fabrica de provedores a partir do snapshot de configuracao resolvido."""

from __future__ import annotations

from .base import ConfigurationError
from .local import LocalTranscriptionProvider
from .remote import RemoteTranscriptionProvider


def create_provider(snapshot: dict, *, local_engine_factory=None, remote_client_factory=None):
    """Cria o provedor pedido. Snapshot invalido -> ConfigurationError (sem fallback)."""
    snap = snapshot or {}
    kind = str(snap.get("provider") or "local").strip().lower()
    if kind == "local":
        return LocalTranscriptionProvider(
            snap.get("model") or "large-v3-turbo",
            snap.get("lang") or "pt",
            snap.get("whisper_device") or "auto",
            snap.get("whisper_compute") or "auto",
            snap.get("whisper_threads"),
            snap.get("whisper_beam") if snap.get("whisper_beam") is not None else 1,
            engine_factory=local_engine_factory,
        )
    if kind == "remote":
        return RemoteTranscriptionProvider(
            snap.get("remote_api_url") or "",
            snap.get("remote_model") or "",
            snap.get("api_key"),
            snap.get("remote_timeout_s", 120.0),
            client_factory=remote_client_factory,
        )
    raise ConfigurationError(
        f"Provedor de transcricao invalido: {kind!r} (use 'local' ou 'remote')."
    )
