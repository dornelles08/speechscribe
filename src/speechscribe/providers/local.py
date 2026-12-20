"""Provedor local: faster-whisper nesta maquina (comportamento historico).

O import do motor e lazy (so em prepare) para o modo remoto nunca importar
nem carregar o faster-whisper.
"""

from __future__ import annotations

import numpy as np

from .base import (
    ProviderInfo,
    TranscriptionFailedError,
    TranscriptionProviderError,
    is_silence,
    validate_audio,
)


def _default_engine_factory(model, lang, device, compute, threads, beam):
    from ..transcriber import Transcriber

    return Transcriber(model, lang, device, compute, threads, beam)


class LocalTranscriptionProvider:
    supports_partials = True
    supports_streaming = False

    def __init__(self, model, lang="pt", device="auto", compute="auto",
                 threads=None, beam=1, *, engine_factory=None):
        self.model, self.lang = model, lang
        self.device, self.compute = device, compute
        self.threads, self.beam = threads, beam
        self._engine_factory = engine_factory or _default_engine_factory
        self._engine = None
        self._cancelled = False
        self.info = ProviderInfo(
            kind="local", model=model,
            detail=f"{device}/{compute}", supports_partials=True,
        )

    def prepare(self) -> ProviderInfo:
        if self._engine is None:
            try:
                self._engine = self._engine_factory(
                    self.model, self.lang, self.device, self.compute,
                    self.threads, self.beam,
                )
            except TranscriptionProviderError:
                raise
            except Exception as e:  # noqa: BLE001 - vira erro tipado p/ UI
                raise TranscriptionFailedError(
                    f"Falha ao carregar o modelo Whisper local '{self.model}': {e}"
                ) from e
            detail = f"{getattr(self._engine, 'device', self.device)}/" \
                     f"{getattr(self._engine, 'compute', self.compute)}"
            self.info = ProviderInfo(
                kind="local", model=self.model, detail=detail,
                supports_partials=True,
            )
        return self.info

    def check(self) -> ProviderInfo:
        return self.prepare()

    def transcribe(self, audio: np.ndarray, *, language: str) -> str:
        arr = validate_audio(audio)
        if self._cancelled:
            from .base import ProviderCancelledError

            raise ProviderCancelledError("Transcricao local cancelada.")
        if is_silence(arr):
            return ""
        if self._engine is None:
            self.prepare()
        try:
            return self._engine.transcribe(arr, language=language)
        except TranscriptionProviderError:
            raise
        except Exception as e:  # noqa: BLE001
            raise TranscriptionFailedError(f"Falha na transcricao local: {e}") from e

    def request_cancel(self) -> None:
        # Inferencia em voo nao e interrompivel; vale do proximo trecho em diante.
        self._cancelled = True

    def clear_cancel(self) -> None:
        self._cancelled = False

    def close(self) -> None:
        self._engine = None
