from __future__ import annotations

import itertools
from dataclasses import replace
from datetime import date, timedelta

import numpy as np
import polars as pl
import pytest

from medsupply import allocate, backtest, capacity, config

from .test_allocate import _context

CFG = config.load()


# ---------------------------------------------------------------- tests on weekly numbers


def test_the_sign_flip_test_matches_brute_force() -> None:
    d = np.array([-5.0, -3.0, 2.0, -1.0, 0.0, -4.0])
    one, two = backtest.sign_flip(d)
    sums = [float(np.dot(s, np.abs(d))) for s in itertools.product((1, -1), repeat=len(d))]
    assert one == pytest.approx(np.mean([x <= d.sum() for x in sums]))
    assert two == pytest.approx(np.mean([abs(x) >= abs(d.sum()) for x in sums]))
    assert backtest.sign_flip(np.array([-1.0] * 5))[0] == pytest.approx(1 / 32)
    assert backtest.sign_flip(np.zeros(4)) == (1.0, 1.0)
    with pytest.raises(ValueError, match="too many"):
        backtest.sign_flip(np.ones(21))


def test_block_resamples_are_runs_of_consecutive_weeks() -> None:
    idx = backtest.block_resamples(17, 3, 500, 2020)
    assert idx.shape == (500, 17)
    assert idx.min() >= 0
    assert idx.max() <= 16
    for row in idx[:50]:
        for b in range(0, 15, 3):  # blocks start at 0, 3, 6, ...; the last is cut to 2 weeks
            assert row[b + 1] == row[b] + 1
            assert row[b + 2] == row[b] + 2
    assert np.array_equal(idx, backtest.block_resamples(17, 3, 500, 2020))
    counts = np.bincount(idx.ravel(), minlength=17)
    assert counts[8] > counts[0]  # moving blocks reach the middle weeks more often
    with pytest.raises(ValueError):
        backtest.block_resamples(2, 3, 10, 1)
    assert set(idx[:, 0]) == set(range(15))  # every start 0 .. n-3 is drawn


def test_weekly_refuses_policies_on_different_weeks() -> None:
    out = pl.DataFrame(
        {
            "policy": ["a", "a", "b", "b"],
            "decision": [date(2020, 11, 2), date(2020, 11, 9)] * 2,
            "unmet": [1.0, 2.0, 3.0, 4.0],
        }
    )
    assert backtest.weekly(out)["b"].tolist() == [3.0, 4.0]
    shifted = out.with_columns(
        pl.when(pl.col("policy") == "b")
        .then(pl.col("decision") + timedelta(days=7))
        .otherwise(pl.col("decision"))
        .alias("decision")
    )
    with pytest.raises(ValueError, match="different weeks"):
        backtest.weekly(shifted)


def test_the_best_simple_rule_and_its_ties() -> None:
    totals = {"population": 5.0, "cases": 3.0, "census": 3.0, "excess": 4.0, "scenarios": 0.0}
    assert backtest.best_simple(totals) == "cases"


def _weekly(f: list[float], **simple: list[float]) -> dict[str, np.ndarray]:
    w = {r: np.array(simple.get(r, [100.0] * len(f))) for r in allocate.SIMPLE}
    w["scenarios"] = np.array(f)
    return w


def test_the_best_simple_rule_is_chosen_again_in_every_resample() -> None:
    # census is best overall, but cases is best in the first weeks: a resample of the
    # first weeks must compare (f) with cases, not census
    w = _weekly([5, 5, 5, 5, 5, 5], cases=[1, 1, 1, 50, 50, 50], census=[10] * 6)
    idx = np.array([[0, 1, 2, 0, 1, 2], [3, 4, 5, 3, 4, 5]])
    iv, best = backtest.versus_best_simple(w, "scenarios", idx, 0.95)
    assert best == "census"
    assert iv.estimate == pytest.approx(30 - 60)
    stats = sorted([30 - 6, 30 - 60])  # first resample vs cases, second vs census
    assert iv.lo == pytest.approx(np.quantile(stats, 0.025))
    assert iv.hi == pytest.approx(np.quantile(stats, 0.975))


def test_a_difference_and_its_interval() -> None:
    w = _weekly([1, 2, 3])
    w["point"] = np.array([2.0, 2.0, 5.0])
    idx = np.array([[0, 0, 0], [2, 2, 2], [0, 1, 2]])
    iv = backtest.difference(w, "scenarios", "point", idx, 0.5)
    assert iv.estimate == -3
    assert (iv.lo, iv.hi) == pytest.approx(tuple(np.quantile([-3, -6, -3], [0.25, 0.75])))


# ---------------------------------------------------------------- outcomes


def test_outcomes_count_unmet_patient_days_by_hand() -> None:
    ctx, s, decisions = _context()
    t = decisions[0]
    held = allocate.held_indices(ctx, s, t)
    demand = ctx.panel.demand[:, held]
    x = np.array([1, 3, 0, 0])
    placed = pl.DataFrame(
        {
            "window": "w",
            "decision": t,
            "policy": "census",
            "county": ctx.panel.counties,
            "units": x,
            "unplaced": s.k - 4,
        }
    )
    svi = np.array([0.9, 0.1, 0.8, 0.2])
    s = replace(s, weights=1 + 2 * svi)
    out = backtest.outcomes(placed, s, ctx, svi).row(0, named=True)
    per = np.maximum(demand - s.normal[:, None] - x[:, None], 0).sum(axis=1)
    assert out["unmet"] == pytest.approx(per.sum())
    assert out["unmet_weighted"] == pytest.approx((per * (1 + 2 * svi)).sum())
    assert out["unmet_high_svi"] == pytest.approx(per[[0, 2]].sum())  # above the median 0.5
    assert (out["units_placed"], out["unplaced"]) == (4, s.k - 4)


def test_references_add_no_units_and_e_with_its_idle_units() -> None:
    ctx, s, decisions = _context()
    placed = backtest.with_references(allocate.place_window(s, ctx), s, ctx)
    none = placed.filter(pl.col("policy") == backtest.NONE)
    assert none["units"].sum() == 0
    assert (none["unplaced"] == s.k).all()
    for t in decisions:
        point = placed.filter((pl.col("policy") == "point") & (pl.col("decision") == t))
        filled = placed.filter(
            (pl.col("policy") == backtest.FILLED) & (pl.col("decision") == t)
        ).sort("county")
        assert (filled["units"].to_numpy() >= point.sort("county")["units"].to_numpy()).all()
        assert (filled["units"].to_numpy() <= s.caps).all()
    out = backtest.outcomes(placed, s, ctx, np.array([0.1, 0.2, 0.3, 0.4]))
    totals = dict(out.group_by("policy").agg(pl.col("unmet").sum()).iter_rows())
    assert totals[backtest.FILLED] <= totals["point"] + 1e-9  # more units never hurt
    assert totals["oracle"] <= min(totals.values()) + 1e-9
    assert totals[backtest.NONE] >= max(totals.values()) - 1e-9


def test_fill_idle_hands_units_out_by_census_within_caps() -> None:
    ctx, s, decisions = _context()
    t = decisions[0]
    o = ctx.panel.at(date(2020, 9, 6))
    x = np.array([0, 0, 0, 0])
    filled = backtest.fill_idle(x, 10, t, s, ctx)
    want, _ = allocate.proportional(ctx.panel.demand[:, o], s.caps, 10)
    assert np.array_equal(filled, want)


def test_compare_reports_every_comparison() -> None:
    ctx, s, _ = _context()
    out = backtest.outcomes(
        backtest.with_references(allocate.place_window(s, ctx), s, ctx),
        s,
        ctx,
        np.array([0.1, 0.2, 0.3, 0.4]),
    )
    cfg = replace(CFG, backtest=replace(CFG.backtest, bootstrap=200, block_weeks=2))
    rows, summary = backtest.compare(out, cfg)
    names = {r["comparison"] for r in rows}
    assert "scenarios - best simple" in names
    assert "point_filled - point" in names
    assert all(r["lo"] <= r["hi"] for r in rows)
    t = summary["totals"]
    assert summary["estimate"] == pytest.approx(t["scenarios"] - t[summary["best_simple"]])
    assert summary["interval_below_zero"] == (summary["hi"] < 0)
    assert summary["weeks"] == 3


# ---------------------------------------------------------------- runs and capacity


def test_runs_change_one_thing_each() -> None:
    rs = backtest.runs(CFG)
    assert rs[0] == backtest.Run("primary", 0.10, 7)
    names = [r.name for r in rs]
    assert len(names) == len(set(names))
    expected = {"k_share 0.05", "k_share 0.2", "lead 14", "lambda 0.5", "lambda 1", "lambda 2"}
    expected |= {"confirmed only", "baseline 28", "baseline 112", "licensed beds"}
    assert expected <= set(names)
    base = rs[0]
    for r in rs[1:]:
        fields = ("k_share", "lead_days", "equity_lambda", "baseline_days", "demand", "licensed")
        changed = [f for f in fields if getattr(r, f) != getattr(base, f)]
        assert len(changed) == 1, r


def test_licensed_capacity_scales_licensed_beds_by_the_statewide_share() -> None:
    start = date(2020, 9, 1)
    days = [start + timedelta(days=d) for d in range(60)]
    daily = pl.DataFrame(
        {
            "county": ["A"] * 60 + ["B"] * 60,
            "date": days * 2,
            "demand": [2.0] * 60 + [6.0] * 60,
            "icu_available": [2.0] * 60 + [2.0 if d < 30 else 6.0 for d in range(60)],
        }
    )
    counties = pl.DataFrame({"county": ["A", "B", "C"], "icu_licensed": [10, 30, 99]})
    w = capacity.Window("w", date(2020, 11, 2), date(2020, 11, 9), 7, 7, 1)
    lo, _ = w.baseline(56)
    got = backtest.licensed_capacity(daily, counties, w, CFG, ["A", "B"])
    in_base = [d for d in days if d >= lo]
    room = [(4 + (8 if (d - start).days < 30 else 12)) / 40 for d in in_base]
    share = float(np.median(room))
    assert got["county"].to_list() == ["A", "B"]
    assert got["capacity"].to_list() == pytest.approx([10 * share, 30 * share])
    with pytest.raises(ValueError, match="licensed"):
        backtest.licensed_capacity(daily, counties, w, CFG, ["A", "D"])
