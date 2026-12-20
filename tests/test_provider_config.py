"""Config de provedor: precedencia, chave fora do JSON, dialogo."""

from __future__ import annotations

import pytest

from speechscribe import app as app_mod
from speechscribe.app import SettingsDialog, apply_overrides
from speechscribe.config import Config
from speechscribe.providers import ConfigurationError, create_provider

ENV_KEYS = ("TRANSCRIPTION_PROVIDER", "TRANSCRIPTION_API_URL",
            "TRANSCRIPTION_MODEL", "TRANSCRIPTION_TIMEOUT_S",
            "TRANSCRIPTION_API_KEY")


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    for k in ENV_KEYS:
        monkeypatch.delenv(k, raising=False)


def test_defaults_are_local(tmp_path):
    cfg = Config(tmp_path / "settings.json")
    snap = cfg.provider_snapshot()
    assert snap["provider"] == "local"
    assert snap["remote_model"] == "whisper-large-v3-turbo"
    assert snap["remote_timeout_s"] == 120.0
    assert snap["api_key"] is None


def test_env_overrides_file(tmp_path, monkeypatch):
    path = tmp_path / "settings.json"
    path.write_text('{"transcription_provider": "local"}', encoding="utf-8")
    monkeypatch.setenv("TRANSCRIPTION_PROVIDER", "remote")
    monkeypatch.setenv("TRANSCRIPTION_API_URL", "http://desktop:8000/v1")
    monkeypatch.setenv("TRANSCRIPTION_MODEL", "whisper-large-v3")
    monkeypatch.setenv("TRANSCRIPTION_TIMEOUT_S", "90")
    snap = Config(path).provider_snapshot()
    assert snap["provider"] == "remote"
    assert snap["remote_api_url"] == "http://desktop:8000/v1"
    assert snap["remote_model"] == "whisper-large-v3"
    assert snap["remote_timeout_s"] == 90.0


def test_api_key_never_persisted(tmp_path, monkeypatch):
    secret = "chave-sentinela-nao-salvar"
    monkeypatch.setenv("TRANSCRIPTION_API_KEY", secret)
    path = tmp_path / "settings.json"
    cfg = Config(path)
    assert cfg.provider_snapshot()["api_key"] == secret
    cfg.set("api_key", secret)  # defensivo: save() deve remover
    cfg.save()
    text = path.read_text(encoding="utf-8")
    assert secret not in text
    assert "api_key" not in text


def test_invalid_timeout_env_is_configuration_error():
    with pytest.raises(ConfigurationError):
        create_provider({"provider": "remote",
                         "remote_api_url": "http://desktop:8000/v1",
                         "remote_model": "whisper-large-v3-turbo",
                         "api_key": "k", "remote_timeout_s": "abc"})


def test_invalid_provider_is_configuration_error_without_fallback():
    with pytest.raises(ConfigurationError):
        create_provider({"provider": "nuvem-magica"})


def test_apply_overrides_provider_args(tmp_path):
    cfg = Config(tmp_path / "settings.json")
    apply_overrides(cfg, provider="remote",
                    remote_url="http://desktop:8000/v1",
                    remote_model="whisper-large-v3", remote_timeout=45.0)
    assert cfg.get("transcription_provider") == "remote"
    assert cfg.get("remote_api_url") == "http://desktop:8000/v1"
    assert cfg.get("remote_timeout_s") == 45.0


def test_settings_dialog_rejects_bad_remote_url(qapp, tmp_path, monkeypatch):
    cfg = Config(tmp_path / "settings.json")
    dlg = SettingsDialog(cfg)
    dlg.cmb_provider.setCurrentIndex(dlg.cmb_provider.findData("remote"))
    dlg.edit_remote_url.setText("ftp://desktop:8000/v1")
    warnings = []
    monkeypatch.setattr(app_mod.QMessageBox, "warning",
                        staticmethod(lambda *a, **k: warnings.append(a)))
    dlg._save()
    assert warnings
    assert cfg.get("transcription_provider", "local") == "local"  # nada salvo
    dlg.close()
