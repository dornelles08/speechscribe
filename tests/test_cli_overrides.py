"""Overrides de CLI: None = nao informado; valor igual ao default vale."""

from __future__ import annotations

from pathlib import Path

from speechscribe.app import apply_overrides
from speechscribe.config import Config


def test_no_override_keeps_config(tmp_path):
    cfg = Config(tmp_path / "settings.json")
    cfg.set("model", "tiny")
    apply_overrides(cfg)  # todos None
    assert cfg.get("model") == "tiny"


def test_explicit_default_value_still_overrides(tmp_path):
    cfg = Config(tmp_path / "settings.json")
    cfg.set("whisper_beam", 5)
    apply_overrides(cfg, whisper_beam=1)  # 1 era o antigo default ignorado
    assert cfg.get("whisper_beam") == 1


def test_zero_threads_and_path_out_dir(tmp_path):
    cfg = Config(tmp_path / "settings.json")
    apply_overrides(cfg, whisper_threads=0, out_dir=tmp_path / "x")
    assert cfg.get("whisper_threads") == 0
    assert cfg.get("out_dir") == str(Path(tmp_path / "x"))
