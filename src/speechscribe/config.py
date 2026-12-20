"""Gerenciamento de configuracoes do SpeechScribe.

As configuracoes sao salvas em settings.json na pasta de dados do app
(ao lado do executavel (PyInstaller) ou em src/ em modo desenvolvimento).
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

# Pasta de dados: ao lado do executavel (PyInstaller) ou do repositorio (dev)
if getattr(sys, "frozen", False):  # executavel congelado pelo PyInstaller
    DATA_DIR = Path(sys.executable).resolve().parent.parent
else:
    DATA_DIR = Path(__file__).resolve().parent.parent.parent

SETTINGS_PATH = DATA_DIR / "settings.json"
ENV_PATH = DATA_DIR / ".env"


def _load_env_file() -> None:
    """Carrega variaveis de ambiente de um arquivo .env (se existir).

    Variaveis ja definidas no ambiente nao sao sobrescritas. Nao ha dependencia
    externa (python-dotenv): leitura manual de linhas KEY=VAL, ignorando
    comentarios e linhas vazias. Aspas ao redor do valor sao removidas.
    """
    if not ENV_PATH.exists():
        return
    try:
        for raw in ENV_PATH.read_text(encoding="utf-8").splitlines():
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            if "=" not in line:
                continue
            key, _, value = line.partition("=")
            key = key.strip()
            value = value.strip().strip('"').strip("'")
            if key and key not in os.environ:
                os.environ[key] = value
    except OSError:  # arquivo nao legível: segue sem as variaveis do .env
        pass


# Carrega .env na importacao do modulo, para que TRANSCRIPTION_API_KEY e
# demais variaveis estejam disponiveis antes de Config ser instanciado.
_load_env_file()

DEFAULTS: dict[str, Any] = {
    "model": "large-v3-turbo",
    "lang": "pt",
    "device": None,  # None = microfone padrao
    "whisper_device": "auto",
    "whisper_compute": "auto",
    "whisper_threads": None,
    "whisper_beam": 1,
    # Provedor de transcricao: "local" (padrao historico) ou "remote" (API Vox/OpenAI).
    # A chave (TRANSCRIPTION_API_KEY) fica SO no ambiente, nunca neste arquivo.
    "transcription_provider": "local",
    "remote_api_url": "",
    "remote_model": "whisper-large-v3-turbo",
    "remote_timeout_s": 120.0,
    "out_dir": str(DATA_DIR / "data" / "transcricoes"),
    "silence_end": 0.7,
    "max_segment_s": 15.0,
    "theme": "dark",
    "check_updates": True,
    "save_txt": True,      # salvar arquivo final da transcricao (.txt)
    "save_segments": True, # salvar segmentos da transcricao (.json)
}


class Config:
    """Carrega e salva configuracoes em JSON."""

    def __init__(self, path: Path | str = SETTINGS_PATH):
        self.path = Path(path)
        self._data = dict(DEFAULTS)
        self.load()

    # Variaveis de ambiente que sobrescrevem o settings.json (nunca a chave:
    # TRANSCRIPTION_API_KEY e lida direto do ambiente em Config.api_key).
    _ENV_OVERRIDES = {
        "TRANSCRIPTION_PROVIDER": "transcription_provider",
        "TRANSCRIPTION_API_URL": "remote_api_url",
        "TRANSCRIPTION_MODEL": "remote_model",
        "TRANSCRIPTION_TIMEOUT_S": "remote_timeout_s",
    }

    def load(self) -> None:
        if self.path.exists():
            try:
                raw = json.loads(self.path.read_text(encoding="utf-8"))
                if isinstance(raw, dict):
                    self._data.update(raw)
            except Exception:  # arquivo corrompido: mantem padroes
                pass
        for env_key, cfg_key in self._ENV_OVERRIDES.items():
            value = os.environ.get(env_key, "").strip()
            if not value:
                continue
            if cfg_key == "remote_timeout_s":
                try:
                    value = float(value)
                except ValueError:
                    pass  # factory valida e reporta como ConfigurationError
            self._data[cfg_key] = value

    @property
    def api_key(self) -> str | None:
        """Chave da API remota: somente do ambiente, nunca persistida."""
        return os.environ.get("TRANSCRIPTION_API_KEY", "").strip() or None

    def provider_snapshot(self) -> dict:
        """Configuracao resolvida (arquivo+ambiente) para a fabrica de provedores."""
        return {
            "provider": self._data.get("transcription_provider", "local"),
            "model": self._data.get("model", "large-v3-turbo"),
            "lang": self._data.get("lang", "pt"),
            "whisper_device": self._data.get("whisper_device", "auto"),
            "whisper_compute": self._data.get("whisper_compute", "auto"),
            "whisper_threads": self._data.get("whisper_threads"),
            "whisper_beam": self._data.get("whisper_beam", 1),
            "remote_api_url": self._data.get("remote_api_url", ""),
            "remote_model": self._data.get("remote_model", ""),
            "remote_timeout_s": self._data.get("remote_timeout_s", 120.0),
            "api_key": self.api_key,
        }

    def save(self) -> None:
        self._data.pop("api_key", None)  # defensivo: chave nunca vai ao JSON
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(
            json.dumps(self._data, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    def get(self, key: str, default: Any = None) -> Any:
        return self._data.get(key, default)

    def set(self, key: str, value: Any) -> None:
        self._data[key] = value

    def __getitem__(self, key: str) -> Any:
        return self._data[key]

    def __setitem__(self, key: str, value: Any) -> None:
        self._data[key] = value

    def __contains__(self, key: str) -> bool:
        return key in self._data

    def as_dict(self) -> dict[str, Any]:
        return dict(self._data)
