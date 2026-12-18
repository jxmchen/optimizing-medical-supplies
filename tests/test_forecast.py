from __future__ import annotations

from dataclasses import replace
from datetime import date, timedelta

import numpy as np
import polars as pl
import pytest

from medsupply import config, forecast
from medsupply.forecast import Panel

CFG = config.load()


def _panel(days: int = 150, counties: int = 4, seed: int = 0) -> Panel:
    """Smooth waves with noise, from DATA_START, enough for a few dozen origins."""
    rng = np.random.default_rng(seed)
    t = np.arange(days)
    scale = np.array([5.0, 40.0, 300.0, 1.0])[:counties]
    wave = 1 + 0.8 * np.sin(t / 25)[None] + 0.002 * t[None]
    demand = np.round(rng.poisson(scale[:, None] * wave)).astype(float)
    cases = np.cumsum(rng.poisson(scale[:, None] * 3 * wave), axis=1).astype(float)
    return Panel(
        [f"C{i}" for i in range(counties)],
        config.DATA_START,
        demand,
        cases,
        np.array([1e5, 5e5, 4e6, 2e4])[:counties],
    )


def test_horizons_and_the_first_origin() -> None:
    assert forecast.horizons(CFG, 7).tolist() == list(range(8, 15))
    assert forecast.horizons(CFG, 14).tolist() == list(range(15, 22))
    assert forecast.first_origin(CFG) == date(2020, 5, 14)


def test_the_pool_holds_origins_whose_last_horizon_was_observed() -> None:
    t = date(2020, 11, 2)  # last observed 11-01; horizon 14 -> origins up to 10-18
    assert forecast.in_pool(CFG, date(2020, 10, 18), t, 7)
    assert not forecast.in_pool(CFG, date(2020, 10, 19), t, 7)
    assert forecast.in_pool(CFG, date(2020, 10, 11), t, 14)
    assert not forecast.in_pool(CFG, date(2020, 10, 12), t, 14)


def test_pool_sizes_match_deviation_1() -> None:
    first = forecast.first_origin(CFG)
    for decision, lead, size in [
        (date(2020, 7, 6), 7, 39),
        (date(2020, 11, 2), 7, 158),
        (date(2020, 7, 6), 14, 32),
        (date(2020, 11, 2), 14, 151),
    ]:
        n = sum(
            forecast.in_pool(CFG, first + timedelta(days=d), decision, lead) for d in range(400)
        )
        assert n == size


def test_scored_decisions() -> None:
    s = forecast.scored_decisions(CFG)
    assert list(s) == ["development", "primary", "secondary-1", "secondary-2"]
    assert len(s["development"]) == 17
    assert s["development"][0] == date(2020, 7, 6)
    assert s["development"][-1] == date(2020, 10, 26)


def test_slopes_recover_a_line() -> None:
    y = np.array([[1.0, 3.0, 5.0, 7.0]])
    slope, end = forecast._slopes(y)
    assert slope.tolist() == pytest.approx([2.0])
    assert end.tolist() == pytest.approx([7.0])


def test_the_local_trend_shrinks_small_counties_to_the_state_rate() -> None:
    p = _panel()
    o = p.at(date(2020, 6, 1))
    hs = forecast.horizons(CFG, 7)
    window = np.log1p(p.demand[:, o - 13 : o + 1])
    rate, level = forecast._slopes(window)
    state = forecast.state_rate(p, o, 14)
    got = forecast.local_trend(p, o, hs, 14, 10.0)
    implied = (got[:, -1] - got[:, 0]) / (hs[-1] - hs[0])
    size = p.demand[:, o - 13 : o + 1].mean(axis=1)
    expected = (size * rate + 10 * state) / (size + 10)
    unclipped = (level[:, None] + expected[:, None] * hs[None]).min(axis=1) > 0
    assert implied[unclipped] == pytest.approx(expected[unclipped])
    # the largest county keeps nearly its own rate, the smallest nearly the state's
    assert abs(implied[2] - rate[2]) < abs(implied[2] - state)


def test_irls_matches_statsmodels() -> None:
    sm = pytest.importorskip("statsmodels.api")
    rng = np.random.default_rng(1)
    X = np.column_stack([np.ones(400), rng.normal(size=400), rng.normal(size=400)])
    mu = np.exp(X @ np.array([1.0, 0.5, -0.3]))
    y = rng.negative_binomial(2, 2 / (2 + mu)).astype(float)
    for alpha in (0.0, 0.5):
        family = sm.families.Poisson() if alpha == 0 else sm.families.NegativeBinomial(alpha=alpha)
        ref = sm.GLM(y, X, family=family).fit().params
        beta, ok = forecast.irls(X, y, alpha)
        assert ok
        assert beta == pytest.approx(ref, abs=1e-5)
    beta, alpha, ok = forecast.fit_nb(X, y)
    assert ok
    assert 0.2 < alpha < 1.0  # true alpha 0.5
    assert beta == pytest.approx([1.0, 0.5, -0.3], abs=0.15)


def test_crps_matches_the_pairwise_definition() -> None:
    rng = np.random.default_rng(2)
    ens = rng.gamma(2, 3, size=(40, 3))
    y = np.array([1.0, 6.0, 30.0])
    brute = np.abs(ens - y).mean(axis=0) - 0.5 * np.abs(ens[:, None, :] - ens[None, :, :]).mean(
        axis=(0, 1)
    )
    assert forecast.crps(ens, y) == pytest.approx(brute)
    # a one-point ensemble scores its absolute error
    assert forecast.crps(np.array([[4.0]]), np.array([1.0])).tolist() == [3.0]


def test_coverage_counts_the_ends() -> None:
    ens = np.arange(1.0, 102.0)[:, None]  # 1 .. 101
    assert forecast.covered(ens, np.array([26.0]), 0.5).tolist() == [1.0]
    assert forecast.covered(ens, np.array([25.0]), 0.5).tolist() == [0.0]


def _small_cfg() -> config.Config:
    return replace(CFG, forecast=replace(CFG.forecast, scenarios=50))


def test_forecasts_never_use_the_future() -> None:
    cfg = _small_cfg()
    p = _panel()
    fc = forecast.make(p, cfg, 7)
    cut = fc.origins[40]
    later, cases = p.demand.copy(), p.cases.copy()
    later[:, p.at(cut) + 1 :] *= 3  # the future changes; data up to `cut` does not
    cases[:, p.at(cut) + 1 :] *= 5
    fc2 = forecast.make(replace(p, demand=later, cases=cases), cfg, 7)
    for m in forecast.MODELS:
        a, b = fc.log_forecast[m][:41], fc2.log_forecast[m][:41]
        assert np.array_equal(np.isnan(a), np.isnan(b))
        assert np.nan_to_num(a) == pytest.approx(np.nan_to_num(b))
    assert not np.allclose(fc.log_forecast["glm"][-1], fc2.log_forecast["glm"][-1])


def test_the_glm_waits_for_enough_training_origins() -> None:
    fc = forecast.make(_panel(), _small_cfg(), 7)
    glm = fc.log_forecast["glm"]
    h_max = int(fc.horizons[-1])
    first = h_max - 1 + forecast.MIN_TRAINING_ORIGINS
    assert np.isnan(glm[:first]).all()  # whole origins, every horizon
    assert not np.isnan(glm[first:]).any()
    assert not np.isnan(fc.log_forecast["persistence"]).any()


def test_scenarios_are_repeatable_and_drawn_only_from_the_pool() -> None:
    cfg = _small_cfg()
    fc = forecast.make(_panel(), cfg, 7)
    decision = fc.origins[60] + timedelta(days=cfg.forecast.report_lag_days)
    a = forecast.scenarios(fc, cfg, "persistence", decision)
    assert a.shape == (50, 4, 7)
    assert (a >= 0).all()
    assert np.array_equal(a, forecast.scenarios(fc, cfg, "persistence", decision))
    # errors of origins outside the pool cannot reach the scenarios
    usable = set(forecast.pool(fc, cfg, "persistence", decision).tolist())
    poisoned = fc.log_actual.copy()
    outside = [k for k in range(len(fc.origins)) if k not in usable and k != 60]
    poisoned[outside] += 50.0
    fc_poisoned = replace(fc, log_actual=poisoned)
    b = forecast.scenarios(fc_poisoned, cfg, "persistence", decision)
    assert np.array_equal(a, b)


def test_table_round_trip() -> None:
    fc = forecast.make(_panel(), _small_cfg(), 7)
    back = forecast.from_table(forecast.table(fc), 7)
    assert back.origins == fc.origins
    assert back.horizons.tolist() == fc.horizons.tolist()
    for m in forecast.MODELS:
        assert np.array_equal(np.isnan(back.log_forecast[m]), np.isnan(fc.log_forecast[m]))
        assert np.nan_to_num(back.log_forecast[m]) == pytest.approx(
            np.nan_to_num(fc.log_forecast[m])
        )


def test_choose_uses_only_development_at_the_given_lead() -> None:
    rows = [
        ("development", 7, "persistence", 10.0),
        ("development", 7, "glm", 12.0),
        ("development", 7, "local_trend", 11.0),
        ("primary", 7, "glm", 1.0),
        ("development", 14, "glm", 1.0),
    ]
    s = pl.DataFrame(rows, schema=["period", "lead_days", "model", "crps"], orient="row")
    assert forecast.choose(s, 7) == "persistence"
    assert forecast.choose(s, 14) == "glm"


def test_the_fan_sums_scenarios_across_counties() -> None:
    cfg = _small_cfg()
    fc = forecast.make(_panel(), cfg, 7)
    decision = fc.origins[60] + timedelta(days=cfg.forecast.report_lag_days)
    f = forecast.fan(fc, cfg, "persistence", [decision])
    assert f.height == 7
    state = forecast.scenarios(fc, cfg, "persistence", decision).sum(axis=1)
    assert f["q50"].to_list() == pytest.approx(np.quantile(state, 0.5, axis=0).tolist())
    assert (f["q05"] <= f["q95"]).all()
    assert f["date"][0] == fc.origins[60] + timedelta(days=8)


def test_features_use_the_documented_days() -> None:
    p = _panel()
    o = p.at(date(2020, 6, 1))
    f = forecast.features(p, o, 14)
    d, c, per = p.demand[1], p.cases[1], 1e5 / p.population[1]
    c7 = max(c[o] - c[o - 7], 0) * per
    c14 = max(c[o] - c[o - 14], 0) * per
    expected = [
        1.0,
        np.log1p(d[o]),
        np.log1p(d[o]) - np.log1p(d[o - 7]),
        np.log1p(d[o]) - np.log1p(d[o - 13]),
        np.log1p(c7),
        np.log1p(c14),
        np.log1p(c7) - np.log1p(c14 - c7),
        forecast.state_rate(p, o, 14),
    ]
    assert f[1] == pytest.approx(expected)


def test_persistence_and_the_local_trend_draw_the_same_origins() -> None:
    cfg = _small_cfg()
    fc = forecast.make(_panel(), cfg, 7)
    decision = fc.origins[60] + timedelta(days=cfg.forecast.report_lag_days)
    a = forecast.pool(fc, cfg, "persistence", decision)
    b = forecast.pool(fc, cfg, "local_trend", decision)
    assert np.array_equal(a, b)
    # identical errors would give identical scenarios: swap the local trend's in
    swapped = replace(
        fc, log_forecast={**fc.log_forecast, "local_trend": fc.log_forecast["persistence"]}
    )
    assert np.array_equal(
        forecast.scenarios(swapped, cfg, "local_trend", decision),
        forecast.scenarios(fc, cfg, "persistence", decision),
    )


def test_an_origin_outside_the_forecasts_is_refused() -> None:
    fc = forecast.make(_panel(), _small_cfg(), 7)
    with pytest.raises(ValueError, match="no forecast origin"):
        fc.index(fc.origins[0] - timedelta(days=1))
    with pytest.raises(ValueError, match="no forecast origin"):
        fc.index(fc.origins[-1] + timedelta(days=1))
    with pytest.raises(ValueError, match="consecutive"):
        replace(fc, origins=[*fc.origins[:-1], fc.origins[-1] + timedelta(days=1)])


def test_a_missing_feature_is_refused() -> None:
    p = _panel()
    cases = p.cases.copy()
    cases[0, 60] = np.nan
    with pytest.raises(ValueError, match="feature is missing"):
        forecast.make(replace(p, cases=cases), _small_cfg(), 7)
