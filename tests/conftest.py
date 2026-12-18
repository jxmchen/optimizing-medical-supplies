"""Shared fixtures."""

from __future__ import annotations

import pytest

from medsupply import config


@pytest.fixture(autouse=True)
def _outputs_in_tmp(
    monkeypatch: pytest.MonkeyPatch, tmp_path_factory: pytest.TempPathFactory
) -> None:
    """Run records, data and saved results from tests never land in the project's data/."""
    monkeypatch.setattr(config, "RUNS_DIR", tmp_path_factory.mktemp("runs"))
    monkeypatch.setattr(config, "DATA_DIR", tmp_path_factory.mktemp("data"))
