from __future__ import annotations

from datetime import timedelta
from pathlib import Path

import polars as pl
import pytest

from medsupply import capacity, cli, config, describe, store
from medsupply.data import download
from medsupply.report import figures

from . import rawdata


@pytest.fixture
def described(monkeypatch: pytest.MonkeyPatch) -> store.Results:
    raw = download.raw_dir()
    rawdata.write(raw, config.load())
    rawdata.pin(monkeypatch, raw)
    assert cli.main(["data"]) == 0
    assert cli.main(["describe"]) == 0
    return store.load("describe", config.load(), inputs=download.checksums())


def test_describe_saves_its_tables(described: store.Results) -> None:
    assert set(described.tables) == {
        "capacity",
        "statewide",
        "held",
        "by_county",
        "suspected_by_month",
    }
    assert set(described.facts) == {"primary", "secondary-1", "secondary-2"}
    caps = described.tables["capacity"]
    assert caps.group_by("window").len()["len"].to_list() == [56, 56, 56]


def test_unmet_demand_adds_up(described: store.Results) -> None:
    held, by = described.tables["held"], described.tables["by_county"]
    for name, info in described.facts.items():
        h = held.filter(pl.col("window") == name)
        assert info["unmet_patient_days_no_units"] == pytest.approx(h["unmet_no_units"].sum())
        b = by.filter(pl.col("window") == name)
        assert b["unmet_patient_days"].sum() == pytest.approx(h["unmet_no_units"].sum())
        assert h["date"].min().isoformat() == info["held_start"]  # type: ignore[union-attr]
        assert h["date"].max().isoformat() == info["held_end"]  # type: ignore[union-attr]
    assert (held["unmet_no_units"] >= 0).all()


def test_statewide_marks_each_window_s_held_days(described: store.Results) -> None:
    s = described.tables["statewide"]
    for name, info in described.facts.items():
        rows = s.filter(pl.col("window") == name)
        assert rows["normal_capacity"].unique().to_list() == [info["normal_capacity"]]
        assert rows["date"].min().isoformat() == info["held_start"]  # type: ignore[union-attr]
    assert s["date"].min().isoformat() == config.load().periods.dev_start  # type: ignore[union-attr]


def test_strain_is_missing_where_capacity_is_zero() -> None:
    cfg = config.load()
    w = capacity.windows(cfg)[0]
    daily = pl.DataFrame(
        {"county": ["A", "B"], "date": [w.held_start, w.held_start], "demand": [3, 6]}
    )
    caps = pl.DataFrame({"county": ["A", "B"], "capacity": [0.0, 4.0], "window": [w.name, w.name]})
    held = describe.held_days(daily, caps, cfg).sort("county")
    assert held["strain"].to_list() == [None, 1.5]
    assert held["unmet_no_units"].to_list() == [3.0, 2.0]


def test_the_report_draws_every_chart_in_both_themes(
    described: store.Results, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert cli.main(["forecast"]) == 0
    assert cli.main(["allocate"]) == 0
    assert cli.main(["backtest"]) == 0
    assert cli.main(["report", "--out", str(tmp_path)]) == 0
    names = sorted(p.name for p in (tmp_path / "figures").iterdir())
    assert names == sorted(
        f"{stem}{suffix}.png"
        for stem in (
            "statewide",
            "strain",
            "unmet",
            "capacity",
            "forecast-scores",
            "forecast-fan",
            "placements",
            "outcomes",
            "h1-weekly",
            "sensitivity",
        )
        for suffix in ("", "-dark")
    )
    assert "20 figures" in capsys.readouterr().out
    text = (tmp_path / "results.md").read_text()
    assert "do not edit by hand" in text
    assert "H1" in text


def _hand_built() -> tuple[pl.DataFrame, pl.DataFrame, config.Config]:
    """Two counties over the first three held days of the primary window.
    A: C = 10, demand 12, 30, 9 -> excess 2, 20, 0.  B: C = 15, demand 15, 21, 0 -> 0, 6, 0.
    K = floor(0.10 * 25) = 2; caps = C (cap_ratio 1)."""
    cfg = config.load()
    w = capacity.windows(cfg)[0]
    days = [w.held_start + timedelta(days=i) for i in range(3)]
    daily = pl.DataFrame(
        {
            "county": ["A"] * 3 + ["B"] * 3,
            "date": days * 2,
            "demand": [12, 30, 9, 15, 21, 0],
        }
    )
    caps = pl.DataFrame({"county": ["A", "B"], "capacity": [10.0, 15.0], "window": w.name})
    return describe.held_days(daily, caps, cfg), caps, cfg


def test_by_county_on_hand_built_data() -> None:
    held, _, _ = _hand_built()
    by = describe.by_county(held)
    assert by["county"].to_list() == ["A", "B"]
    assert by["unmet_patient_days"].to_list() == [22.0, 6.0]
    assert by["unmet_share"].to_list() == pytest.approx([22 / 28, 6 / 28])
    assert by["days_over"].to_list() == [2, 1]
    assert by["peak_strain"].to_list() == pytest.approx([3.0, 1.4])


def test_window_facts_on_hand_built_data() -> None:
    held, caps, cfg = _hand_built()
    f = describe.window_facts(held, caps, cfg)["primary"]
    assert f["k_primary"] == 2
    assert f["normal_capacity"] == 25.0
    assert f["unmet_patient_days_no_units"] == 28.0
    assert f["peak_daily_excess"] == 26.0
    assert f["days_excess_above_k"] == 1  # only day 2 (26 > 2); day 1 has 2, not above
    # per day: min(K, sum of min(excess, cap)) = min(2, 2) + min(2, 10 + 6) + 0
    assert f["k_absorbable_bound"] == 4.0
    assert f["counties_over_capacity"] == 2
    assert f["zero_capacity_counties"] == []


def test_a_county_missing_from_capacity_is_an_error() -> None:
    held, caps, cfg = _hand_built()
    daily = held.select("county", "date", "demand")
    with pytest.raises(ValueError, match="no normal capacity"):
        describe.held_days(daily, caps.filter(pl.col("county") == "A"), cfg)


def test_a_window_with_no_excess_still_draws(tmp_path: Path) -> None:
    by = pl.DataFrame(
        {
            "window": ["primary"] * 3,
            "county": ["A", "B", "C"],
            "unmet_patient_days": [0.0, 0.0, 0.0],
            "unmet_share": [0.0, 0.0, 0.0],
        }
    )
    facts = {
        "primary": {"unmet_patient_days_no_units": 0.0, "k_primary": 1, "k_absorbable_bound": 0.0}
    }
    results = store.Results("describe", {"by_county": by}, facts, "", {})
    for theme in figures.THEMES:
        assert figures.unmet_chart(results, tmp_path, theme).exists()
