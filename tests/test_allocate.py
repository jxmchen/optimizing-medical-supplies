from __future__ import annotations

import itertools
from dataclasses import replace
from datetime import date, timedelta

import numpy as np
import polars as pl
import pytest
from scipy.optimize import Bounds, LinearConstraint, milp

from medsupply import allocate, capacity, config, forecast

from .test_forecast import _panel

CFG = config.load()


# ---------------------------------------------------------------- proportional


def test_largest_remainders_with_ties_to_the_earlier_county() -> None:
    x, left = allocate.proportional(np.array([1.0, 1.0, 1.0]), np.array([9, 9, 9]), 4)
    assert x.tolist() == [2, 1, 1]
    assert left == 0
    x, _ = allocate.proportional(np.array([0.5, 0.3, 0.2]), np.array([9, 9, 9]), 7)
    assert x.tolist() == [4, 2, 1]  # 3.5, 2.1, 1.4 -> remainders .5 .1 .4


def test_units_over_a_cap_are_handed_out_again() -> None:
    x, left = allocate.proportional(np.array([8.0, 1.0, 1.0]), np.array([2, 9, 9]), 10)
    assert x.tolist() == [2, 4, 4]
    assert left == 0


def test_zero_scores_get_nothing_and_full_counties_leave_units_unplaced() -> None:
    x, left = allocate.proportional(np.array([1.0, 0.0, 3.0]), np.array([1, 9, 2]), 10)
    assert x.tolist() == [1, 0, 2]
    assert left == 7
    x, left = allocate.proportional(np.zeros(3), np.array([5, 5, 5]), 4)
    assert x.tolist() == [0, 0, 0]
    assert left == 4


# ---------------------------------------------------------------- the optimizer


def _milp(demand: np.ndarray, normal: np.ndarray, caps: np.ndarray, k: int, w: np.ndarray) -> float:
    """The same problem as a mixed-integer program: x (int), u >= excess - x, u >= 0."""
    s, n, h = demand.shape
    nu = s * n * h
    c = np.concatenate([np.zeros(n), np.repeat(w, h)[None].repeat(s, 0).ravel() / s])
    rows, lb = [], []
    for si, i, d in itertools.product(range(s), range(n), range(h)):
        row = np.zeros(n + nu)
        row[i] = 1.0
        row[n + (si * n + i) * h + d] = 1.0
        rows.append(row)
        lb.append(demand[si, i, d] - normal[i])
    budget = np.concatenate([np.ones(n), np.zeros(nu)])
    res = milp(
        c,
        constraints=[
            LinearConstraint(np.array(rows), lb=np.array(lb), ub=np.inf),
            LinearConstraint(budget[None], lb=0, ub=k),
        ],
        integrality=np.concatenate([np.ones(n), np.zeros(nu)]),
        bounds=Bounds(np.zeros(n + nu), np.concatenate([caps, np.full(nu, np.inf)])),
    )
    assert res.success
    return float(res.fun)


@pytest.mark.parametrize("seed", range(12))
def test_greedy_matches_the_milp(seed: int) -> None:
    rng = np.random.default_rng(seed)
    s, n, h = rng.integers(1, 6), rng.integers(2, 6), rng.integers(1, 4)
    normal = rng.integers(0, 6, n).astype(float) + rng.choice([0.0, 0.5], n)
    demand = rng.gamma(2.0, 3.0, size=(s, n, h)).round(1)
    caps = rng.integers(0, 6, n)
    k = int(rng.integers(0, 12))
    w = 1 + rng.choice([0.0, 0.5, 2.0]) * rng.random(n)
    x, unplaced = allocate.greedy(demand, normal, caps, k, w)
    assert (x <= caps).all() and x.sum() + unplaced == k
    assert allocate.objective(demand, normal, x, w) == pytest.approx(
        _milp(demand, normal, caps, k, w), abs=1e-6
    )


def test_greedy_matches_brute_force_and_leaves_useless_units() -> None:
    demand = np.array([[[5.0, 2.0], [3.0, 3.0]], [[7.0, 1.0], [2.0, 4.0]]])
    normal = np.array([2.0, 2.5])
    caps = np.array([6, 6])
    best = min(
        allocate.objective(demand, normal, np.array([a, b]), np.ones(2))
        for a in range(7)
        for b in range(7)
        if a + b <= 20
    )
    x, unplaced = allocate.greedy(demand, normal, caps, 20, np.ones(2))
    assert allocate.objective(demand, normal, x, np.ones(2)) == pytest.approx(best)
    assert x.tolist() == [5, 2]  # county 0 never exceeds by more than 5, county 1 by 1.5
    assert unplaced == 13


def test_equal_gains_go_to_the_larger_shortfall_before_the_alphabet() -> None:
    # every unit saves a full patient-day in both counties (saturated, as (d) is),
    # but county 1 is much further over capacity
    demand = np.array([[[50.0], [500.0]]])
    x, unplaced = allocate.greedy(demand, np.zeros(2), np.array([5, 5]), 6, np.ones(2))
    assert x.tolist() == [1, 5]
    assert unplaced == 0
    # the tail falls with each unit, so county 1 never takes a level out of order
    x, _ = allocate.greedy(demand, np.zeros(2), np.array([5, 5]), 3, np.ones(2))
    assert x.tolist() == [0, 3]


def test_several_optima_use_the_whole_budget_where_it_helps() -> None:
    demand = np.array([[[2.0], [2.0], [0.0]]])
    x, unplaced = allocate.greedy(demand, np.zeros(3), np.array([3, 3, 3]), 5, np.ones(3))
    assert x.tolist() == [2, 2, 0]  # county 2 never needs a unit
    assert unplaced == 1


def test_missing_values_are_refused() -> None:
    with pytest.raises(ValueError, match="missing"):
        allocate.greedy(np.array([[[np.nan]]]), np.zeros(1), np.array([1]), 1, np.ones(1))
    with pytest.raises(ValueError, match="missing"):
        allocate.proportional(np.array([1.0, np.nan]), np.array([1, 1]), 1)


def test_proportional_stays_within_one_unit_of_its_quota() -> None:
    rng = np.random.default_rng(3)
    for _ in range(200):
        n = int(rng.integers(2, 9))
        score = rng.gamma(1.0, 1.0, n) * rng.integers(0, 2, n)
        if score.sum() == 0:
            continue
        caps = rng.integers(0, 50, n)
        k = int(rng.integers(0, 120))
        x, left = allocate.proportional(score, caps, k)
        assert x.sum() + left == k and (x <= caps).all() and (x[score == 0] == 0).all()
        if left == 0 and (x < caps).all():  # no cap bound: plain largest remainders
            quota = score / score.sum() * k
            assert (np.abs(x - quota) < 1).all()


def test_ties_go_to_the_earlier_county_and_weights_shift_units() -> None:
    demand = np.array([[[3.0], [3.0]]])
    normal = np.zeros(2)
    x, _ = allocate.greedy(demand, normal, np.array([5, 5]), 1, np.ones(2))
    assert x.tolist() == [1, 0]
    x, _ = allocate.greedy(demand, normal, np.array([5, 5]), 1, np.array([1.0, 1.5]))
    assert x.tolist() == [0, 1]


# ---------------------------------------------------------------- the 2020 method


def test_growth_projection_recovers_an_exponential() -> None:
    p = _panel(counties=2)
    days = np.arange(p.days, dtype=float)
    cases = np.vstack([np.exp(1 + 0.05 * days), np.zeros(p.days)])
    p = replace(p, cases=cases)
    o, held = 60, np.arange(68, 75)
    got = allocate.growth_projection(p, o, held, 0.1, 14)
    expected = 0.1 * (np.exp(1 + 0.05 * held) - np.exp(1 + 0.05 * (held - 14)))
    assert got[0] == pytest.approx(expected, rel=1e-6)
    assert got[1].tolist() == [0.0] * 7  # no cases: projected 0


def test_the_calibrated_share() -> None:
    p = _panel(days=260)
    lo = p.at(date.fromisoformat(CFG.periods.dev_start))
    hi = p.at(date.fromisoformat(CFG.periods.dev_end))
    ratios = [
        p.demand[:, d].sum() / np.maximum(p.cases[:, d] - p.cases[:, d - 14], 0).sum()
        for d in range(lo, hi + 1)
    ]
    assert allocate.calibrated_share(p, CFG) == pytest.approx(np.mean(ratios))


# ---------------------------------------------------------------- decisions


def _context(days: int = 260) -> tuple[allocate.Context, allocate.Setting, list[date]]:
    cfg = replace(CFG, forecast=replace(CFG.forecast, scenarios=40))
    p = _panel(days=days)
    fc = forecast.make(p, cfg, 7)
    ctx = allocate.Context(p, cfg, fc, "persistence", 0.03)
    decisions = [date(2020, 9, 7) + timedelta(days=7 * i) for i in range(3)]
    w = capacity.Window("w", decisions[0], decisions[-1], 7, 7, 1)
    normal = np.array([4.0, 30.0, 250.0, 0.5])
    s = allocate.Setting(w, normal, np.array([4, 30, 250, 0]), 28, np.ones(4))
    return ctx, s, decisions


def test_every_policy_respects_the_constraints() -> None:
    ctx, s, _ = _context()
    placed = allocate.place_window(s, ctx)
    assert set(placed["policy"]) == set(allocate.POLICIES + allocate.POST_HOC)
    totals = placed.group_by("policy", "decision").agg(
        (pl.col("units").sum() + pl.col("unplaced").first()).alias("all")
    )
    assert (totals["all"] == s.k).all()
    caps = dict(zip(ctx.panel.counties, s.caps.tolist(), strict=True))
    assert all(u <= caps[c] for c, u in placed.select("county", "units").iter_rows())
    assert placed.filter(placed["county"] == "C3")["units"].sum() == 0  # cap 0


def test_the_excess_rule_hands_leftovers_out_by_census() -> None:
    ctx, s, decisions = _context()
    o = ctx.panel.at(forecast.last_observed(ctx.cfg, decisions[0]))
    normal = ctx.panel.demand[:, o].copy()
    normal[0] -= 1  # only county 0 is over capacity, by one patient
    s = replace(s, normal=normal)
    x, left = allocate.decide("excess", decisions[0], s, ctx)
    assert left == 0
    assert x[0] == s.caps[0]  # gets its share first and fills up
    assert x.sum() == s.k


def test_no_policy_but_the_oracle_sees_the_future() -> None:
    ctx, s, decisions = _context()
    t = decisions[1]
    cut = ctx.panel.at(forecast.last_observed(ctx.cfg, t))
    demand, cases = ctx.panel.demand.copy(), ctx.panel.cases.copy()
    demand[:, cut + 1 :] *= 4
    demand[0, cut + 1 :] *= 100  # unevenly, so the oracle has a reason to move
    cases[:, cut + 1 :] *= 4
    p2 = replace(ctx.panel, demand=demand, cases=cases)
    fc2 = forecast.make(p2, ctx.cfg, 7)
    ctx2 = replace(ctx, panel=p2, forecasts=fc2)
    for policy in allocate.POLICIES + allocate.POST_HOC:
        a, _ = allocate.decide(policy, t, s, ctx)
        b, _ = allocate.decide(policy, t, s, ctx2)
        if policy == "oracle":
            assert not np.array_equal(a, b)
        else:
            assert np.array_equal(a, b), policy


def test_an_unknown_policy_is_refused() -> None:
    ctx, s, decisions = _context()
    with pytest.raises(ValueError, match="unknown policy"):
        allocate.decide("coin_flip", decisions[0], s, ctx)


def test_the_forecast_horizons_are_the_held_days() -> None:
    ctx, s, decisions = _context()
    for t in decisions:
        o = ctx.panel.at(forecast.last_observed(ctx.cfg, t))
        held = allocate.held_indices(ctx, s, t)
        assert np.array_equal(held - o, ctx.forecasts.horizons)
        k = ctx.forecasts.index(forecast.last_observed(ctx.cfg, t))
        assert np.expm1(ctx.forecasts.log_actual[k]) == pytest.approx(ctx.panel.demand[:, held])


def test_a_mismatched_lead_or_demand_is_refused() -> None:
    ctx, s, decisions = _context()
    w14 = replace(s.window, lead_days=14)
    with pytest.raises(ValueError, match="lead"):
        allocate.decide("population", decisions[0], replace(s, window=w14), ctx)
    with pytest.raises(ValueError, match="demand"):
        allocate.decide(
            "population", decisions[0], replace(s, demand_column="demand_confirmed"), ctx
        )


def test_the_2020_method_follows_the_shortfall_when_saturated() -> None:
    ctx, s, decisions = _context()
    x, _ = allocate.decide("d_lit", decisions[0], s, ctx)
    o = ctx.panel.at(forecast.last_observed(ctx.cfg, decisions[0]))
    held = allocate.held_indices(ctx, s, decisions[0])
    projected = allocate.growth_projection(
        ctx.panel, o, held, ctx.cfg.allocate.ventilated_share_2020, 14
    )
    over = (projected - s.normal[:, None]).min(axis=1)
    if (over > s.caps).sum() >= 2 and x.sum() < s.caps[over > s.caps].sum():
        # every county is saturated: units go where the projected shortfall is largest
        assert x[int(np.argmax(np.where(s.caps > 0, over, -np.inf)))] > 0
