from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from medsupply import config, tracking


def test_manifest_records_the_run(tmp_path: Path) -> None:
    cfg = config.load()
    with tracking.track("demo", cfg, tmp_path) as run:
        run.log(rows=3)
        run.output(config.DOCS_DIR / "results.md")
    manifest = json.loads((run.path / "manifest.json").read_text())
    assert manifest["status"] == "ok"
    assert manifest["metrics"] == {"rows": 3}
    assert manifest["outputs"] == ["docs/results.md"]
    assert manifest["inputs"] == {}  # this stage read no data
    assert manifest["config"]["run"]["seed"] == cfg.run.seed
    assert manifest["versions"]["statsmodels"]
    assert "commit" in manifest["git"]
    assert tracking.latest("demo", tmp_path) == manifest


def test_a_failed_stage_is_recorded_as_failed(tmp_path: Path) -> None:
    with (
        pytest.raises(RuntimeError, match="stage failed"),
        tracking.track("boom", config.load(), tmp_path),
    ):
        raise RuntimeError("stage failed")
    (path,) = tmp_path.glob("*-boom/manifest.json")
    assert json.loads(path.read_text())["status"] == "failed"
    assert tracking.latest("boom", tmp_path) is None


def test_numpy_values_and_nan_become_plain_json(tmp_path: Path) -> None:
    with tracking.track("nums", config.load(), tmp_path) as run:
        run.log(n=np.int64(3), auc=np.float64(0.61), missing=float("nan"), arr=[np.int32(1)])
    metrics = json.loads((run.path / "manifest.json").read_text())["metrics"]
    assert metrics == {"n": 3, "auc": 0.61, "missing": None, "arr": [1]}


def test_runs_in_the_same_instant_get_their_own_records(tmp_path: Path) -> None:
    cfg = config.load()
    paths = set()
    for _ in range(5):
        with tracking.track("fast", cfg, tmp_path) as run:
            pass
        paths.add(run.path)
    assert len(paths) == 5
    assert len(list(tmp_path.glob("*-fast/manifest.json"))) == 5


def test_latest_matches_the_stage_exactly(tmp_path: Path) -> None:
    cfg = config.load()
    with tracking.track("pre-validate", cfg, tmp_path):
        pass
    assert tracking.latest("validate", tmp_path) is None


def test_a_record_that_cant_be_written_doesnt_hide_the_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def broken() -> dict[str, object]:
        raise OSError("git exploded")

    monkeypatch.setattr(tracking, "git_state", broken)
    with (
        pytest.raises(ValueError, match="the real problem"),
        tracking.track("x", config.load(), tmp_path),
    ):
        raise ValueError("the real problem")


def test_arrays_and_series_become_lists(tmp_path: Path) -> None:
    import polars as pl

    with tracking.track("arrays", config.load(), tmp_path) as run:
        run.log(a=np.array([1.5, 2.0]), s=pl.Series([1, 2]))
    metrics = json.loads((run.path / "manifest.json").read_text())["metrics"]
    assert metrics == {"a": [1.5, 2.0], "s": [1, 2]}


def test_stage_names_are_checked(tmp_path: Path) -> None:
    with (
        pytest.raises(ValueError, match="bad stage name"),
        tracking.track("a/b", config.load(), tmp_path),
    ):
        pass
