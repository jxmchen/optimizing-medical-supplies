from __future__ import annotations

import polars as pl
import pytest
from polars.testing import assert_frame_equal

from medsupply import config, store, tracking


def test_results_round_trip() -> None:
    cfg = config.load()
    table = pl.DataFrame({"a": [1, 2], "b": ["x", "y"]})
    store.save("demo", cfg, {"t": table}, {"n": 2, "nan": float("nan")})
    got = store.load("demo", cfg, inputs=None)
    assert_frame_equal(got.tables["t"], table)
    assert got.facts == {"n": 2, "nan": None}
    assert got.fingerprint == store.fingerprint(cfg)


def test_other_settings_make_results_stale() -> None:
    cfg = config.load()
    store.save("demo", cfg, {}, {})
    other = cfg.with_overrides("run", seed=7)
    with pytest.raises(store.StaleResultsError, match="out of date"):
        store.load("demo", other, inputs=None)
    assert store.load("demo", other, inputs=None, check=False).facts == {}


def test_missing_results_say_how_to_make_them() -> None:
    with pytest.raises(store.StaleResultsError, match="medsupply all"):
        store.load("never-run", config.load(), inputs=None)


def test_saving_again_replaces_the_old_results() -> None:
    cfg = config.load()
    store.save("demo", cfg, {"old": pl.DataFrame({"a": [1]})}, {})
    store.save("demo", cfg, {"new": pl.DataFrame({"a": [2]})}, {})
    path = store.results_dir("demo")
    assert sorted(p.name for p in path.iterdir()) == ["facts.json", "meta.json", "new.parquet"]
    assert [p.name for p in path.parent.iterdir()] == ["demo"]


def test_stage_names_cant_escape_the_results_folder() -> None:
    with pytest.raises(ValueError, match="bad stage name"):
        store.results_dir("../x")


def test_table_names_cant_escape_either() -> None:
    with pytest.raises(ValueError, match="bad stage name"):
        store.save("demo", config.load(), {"../../evil": pl.DataFrame({"a": [1]})}, {})


def test_a_failed_save_leaves_nothing_behind_and_keeps_the_old_results() -> None:
    cfg = config.load()
    store.save("demo", cfg, {"t": pl.DataFrame({"a": [1]})}, {"v": 1})
    with pytest.raises(ValueError, match="Out of range"):
        store.save("demo", cfg, {}, {"bad": _Unserializable()})
    path = store.results_dir("demo")
    assert [p.name for p in path.parent.iterdir()] == ["demo"]
    assert store.load("demo", cfg, inputs=None).facts == {"v": 1}


class _Unserializable:
    def __str__(self) -> str:
        raise ValueError("Out of range")


def test_an_interrupted_swap_is_recovered() -> None:
    cfg = config.load()
    final = store.save("demo", cfg, {}, {"v": 1})
    final.rename(final.with_name("demo.old-abc"))  # crash between the two renames
    assert store.load("demo", cfg, inputs=None).facts == {"v": 1}


def test_damaged_metadata_is_reported_as_stale() -> None:
    cfg = config.load()
    final = store.save("demo", cfg, {}, {})
    (final / "meta.json").write_text("{}")
    with pytest.raises(store.StaleResultsError, match="damaged"):
        store.load("demo", cfg, inputs=None)


def test_inputs_are_recorded() -> None:
    cfg = config.load()
    store.save("demo", cfg, {}, {}, inputs={"transactions": "abc"})
    assert store.load("demo", cfg, inputs=None).inputs == {"transactions": "abc"}


def test_drawing_does_not_mark_results_stale(monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = config.load()
    before = store.fingerprint(cfg)
    real = tracking.versions

    def other() -> dict[str, str | None]:
        return real() | {"matplotlib": "0.1"}

    monkeypatch.setattr(store, "versions", other)
    assert store.fingerprint(cfg) == before
    monkeypatch.setattr(store, "versions", lambda: real() | {"polars": "0.0.1"})
    assert store.fingerprint(cfg) != before


def test_results_from_other_data_are_stale() -> None:
    cfg = config.load()
    store.save("demo", cfg, {}, {}, inputs={"hospital": "abc", "cases": "def"})
    assert store.load("demo", cfg, inputs={"hospital": "abc"}).facts == {}
    with pytest.raises(store.StaleResultsError, match=r"other data \(hospital\)"):
        store.load("demo", cfg, inputs={"hospital": "new", "cases": "def"})
    with pytest.raises(store.StaleResultsError, match="other data"):
        store.load("demo", cfg, inputs={"svi": "abc"})  # never recorded
    assert store.load("demo", cfg, check=False, inputs={"hospital": "new"}).facts == {}
