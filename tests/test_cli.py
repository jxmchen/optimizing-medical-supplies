from __future__ import annotations

import json
from pathlib import Path

import pytest

from medsupply import cli


def test_config_prints_the_resolved_settings(capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["config"]) == 0
    assert json.loads(capsys.readouterr().out)["allocate"]["lead_days"] == 7


def test_a_bad_config_is_a_clean_error(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    bad = tmp_path / "c.toml"
    bad.write_text("[run]\nseed = 1\n")
    assert cli.main(["--config", str(bad), "config"]) == 1
    assert "missing the [periods] section" in capsys.readouterr().err


def test_every_pipeline_stage_is_a_command() -> None:
    assert set(cli.PIPELINE) <= set(cli.STAGES)


def test_a_folder_as_config_is_a_clean_error(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert cli.main(["--config", str(tmp_path), "config"]) == 1
    assert capsys.readouterr().err.startswith("error:")
