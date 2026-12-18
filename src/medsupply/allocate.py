"""Where to put K surge ICU units each week: the rules, the 2020 method, the optimizer.

Analysis plan, section 6, with the clarifications in deviation 4. Every policy
sees only data dated on or before a decision's last observed date, except the
oracle (g), which is given the demand that actually happened.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta
from typing import Any

import numpy as np
import polars as pl
from numpy.typing import NDArray

from . import capacity, config, forecast
from .forecast import Array, Forecasts, Panel

Units = NDArray[np.int64]

POLICIES = (
    "population",
    "cases",
    "census",
    "excess",
    "d_lit",
    "d_cal",
    "point",
    "scenarios",
    "oracle",
)
POST_HOC = ("scenarios_glm",)
SIMPLE = ("population", "cases", "census", "excess")
LABELS = {
    "population": "(a) population",
    "cases": "(b) cases",
    "census": "(c) ICU census",
    "excess": "(c\u2032) current excess",
    "d_lit": "(d-lit) 2020 method, 0.15",
    "d_cal": "(d-cal) 2020 method, calibrated",
    "point": "(e) optimizer, point forecast",
    "scenarios": "(f) optimizer, scenarios",
    "oracle": "(g) oracle",
    "scenarios_glm": "(f-glm) optimizer, GLM scenarios (post hoc)",
}
TIE_DECIMALS = 9


# ---------------------------------------------------------------- the two solvers


def proportional(score: Array, caps: Units, k: int) -> tuple[Units, int]:
    """Units in proportion to `score`, water-filled under the caps, by largest
    remainders with ties to the earlier county. Returns units and the unplaced."""
    n = len(score)
    if np.isnan(score).any():
        raise ValueError("a proportional score is missing")
    x = np.zeros(n, dtype=np.int64)
    left = k
    while left > 0:
        active = (x < caps) & (score > 0)
        if not active.any():
            break
        ideal = np.where(active, score, 0.0) / score[active].sum() * left
        base = np.floor(ideal).astype(np.int64)
        extra = left - int(base.sum())
        remainder = np.where(active, ideal - base, -1.0)
        order = np.lexsort((np.arange(n), -np.round(remainder, TIE_DECIMALS)))
        order = order[active[order]]  # a rounding unit only ever goes to a county in play
        base[order[:extra]] += 1
        new = np.minimum(x + base, caps)
        placed = int((new - x).sum())
        x, left = new, left - placed
        if placed == 0:
            break
    return x, left


def gains(excess: Array, cap: int, weight: float) -> tuple[Array, Array]:
    """For each extra unit, levels 0 .. cap-1: the drop in expected weighted unmet
    patient-days, and the expected weighted excess still above that level.

    `excess` holds demand minus normal capacity for one county over every
    scenario and held day; a unit at level x absorbs min(1, max(0, excess - x)).
    The second array only breaks ties between equal gains (deviation 4).
    """
    e = excess.ravel()
    e = e[e > 0]
    if cap <= 0 or e.size == 0:
        return np.zeros(max(cap, 0)), np.zeros(max(cap, 0))
    levels = np.arange(cap, dtype=np.float64)
    above = e[None, :] - levels[:, None]
    scale = weight / excess.shape[0]
    gain: Array = np.clip(above, 0.0, 1.0).sum(axis=1) * scale
    tail: Array = np.maximum(above, 0.0).sum(axis=1) * scale
    return gain, tail


def greedy(demand: Array, normal: Array, caps: Units, k: int, weights: Array) -> tuple[Units, int]:
    """Minimize mean weighted unmet demand over scenarios (section 6's optimizer).

    demand: (scenarios, counties, held days). Separable, convex and non-increasing
    per county, so taking the k largest marginal gains is exact. Zero-gain units
    stay unplaced. Ties: larger gain, then more expected excess left above the
    unit's level, then the earlier county, then the lower level. Within a county
    both keys fall as the level rises, so every county gets a prefix of levels.
    """
    if np.isnan(demand).any() or np.isnan(normal).any() or np.isnan(weights).any():
        raise ValueError("the optimizer was given a missing value")
    n = demand.shape[1]
    excess = demand - normal[None, :, None]
    g, t, who, level = [], [], [], []
    for i in range(n):
        gi, ti = gains(excess[:, i, :], int(min(caps[i], k)), float(weights[i]))
        keep = np.round(gi, TIE_DECIMALS) > 0
        g.append(np.round(gi[keep], TIE_DECIMALS))
        t.append(np.round(ti[keep], TIE_DECIMALS))
        who.append(np.full(int(keep.sum()), i))
        level.append(np.nonzero(keep)[0])
    gain, tail = np.concatenate(g), np.concatenate(t)
    county, lvl = np.concatenate(who), np.concatenate(level)
    top = np.lexsort((lvl, county, -tail, -gain))[:k]
    x = np.bincount(county[top], minlength=n).astype(np.int64)
    return x, k - len(top)


def objective(demand: Array, normal: Array, x: Units, weights: Array) -> float:
    """Mean over scenarios of weighted unmet patient-days."""
    unmet = np.maximum(demand - normal[None, :, None] - x[None, :, None], 0.0)
    return float((unmet.sum(axis=2) * weights[None]).sum(axis=1).mean())


# ---------------------------------------------------------------- the 2020 method


def growth_projection(p: Panel, o: int, held: NDArray[np.int64], share: float, stay: int) -> Array:
    """(counties, held days) projected ICU demand by the 2020 growth method (deviation 4)."""
    out = np.zeros((len(p.counties), len(held)))
    days = np.arange(o + 1, dtype=np.float64)
    for i in range(len(p.counties)):
        cum = p.cases[i, : o + 1]
        ok = cum > 0
        if ok.sum() < 2:
            continue
        slope, intercept = np.polyfit(days[ok], np.log(cum[ok]), 1)
        new = np.exp(intercept + slope * held) - np.exp(intercept + slope * (held - stay))
        out[i] = share * np.maximum(new, 0.0)
    return out


def calibrated_share(p: Panel, cfg: config.Config) -> float:
    """Statewide ICU demand / trailing 14-day cases, averaged over development days."""
    lo = p.at(date.fromisoformat(cfg.periods.dev_start))
    hi = p.at(date.fromisoformat(cfg.periods.dev_end))
    demand = p.demand[:, lo : hi + 1].sum(axis=0)
    cases = np.maximum(p.cases[:, lo : hi + 1] - p.cases[:, lo - 14 : hi + 1 - 14], 0).sum(axis=0)
    return float(np.mean(demand / cases))


# ---------------------------------------------------------------- decisions


@dataclass(frozen=True)
class Setting:
    """Everything fixed for one window: capacity, K, caps and weights."""

    window: capacity.Window
    normal: Array  # (counties,) C_i, in panel county order
    caps: Units
    k: int
    weights: Array
    demand_column: str = "demand"


def setting(
    p: Panel,
    daily: pl.DataFrame,
    window: capacity.Window,
    cfg: config.Config,
    *,
    k_share: float,
    svi: Array,
    equity_lambda: float = 0.0,
    baseline_days: int | None = None,
    normal: pl.DataFrame | None = None,
) -> Setting:
    """One window's setting. `normal` (county, capacity) replaces the CDPH
    baseline for the licensed-bed sensitivity analysis. Demand follows the panel."""
    if np.isnan(svi).any():
        raise ValueError("a county has no SVI")
    days = cfg.capacity.baseline_days if baseline_days is None else baseline_days
    c = (
        capacity.normal_capacity(daily, window, days, p.demand_column)
        if normal is None
        else normal.sort("county")
    )
    if c["county"].to_list() != p.counties:
        raise ValueError("capacity and forecast counties differ")
    caps = capacity.unit_caps(c, cfg.allocate.cap_ratio)
    return Setting(
        window,
        c["capacity"].to_numpy().astype(np.float64),
        caps["cap"].to_numpy().astype(np.int64),
        capacity.surge_units(c, k_share),
        1.0 + equity_lambda * svi,
        p.demand_column,
    )


@dataclass(frozen=True)
class Context:
    """The inputs every policy can draw on."""

    panel: Panel
    cfg: config.Config
    forecasts: Forecasts  # every model's forecasts at one lead
    chosen: str
    d_cal_share: float


def held_indices(ctx: Context, s: Setting, decision: date) -> NDArray[np.int64]:
    first = decision + timedelta(days=s.window.lead_days)
    start = ctx.panel.at(first)
    return np.arange(start, start + s.window.hold_days, dtype=np.int64)


def decide(policy: str, decision: date, s: Setting, ctx: Context) -> tuple[Units, int]:
    """Units per county (panel order) and units left unplaced."""
    p, cfg, fc = ctx.panel, ctx.cfg, ctx.forecasts
    o = p.at(forecast.last_observed(cfg, decision))
    held = held_indices(ctx, s, decision)
    if fc.lead_days != s.window.lead_days or not np.array_equal(fc.horizons, held - o):
        raise ValueError("the forecasts' lead does not match the window's")
    if fc.counties != p.counties or s.demand_column != p.demand_column:
        raise ValueError("the forecasts, panel and setting must use the same counties and demand")
    if policy == "population":
        return proportional(p.population, s.caps, s.k)
    if policy == "cases":
        return proportional(np.maximum(p.cases[:, o] - p.cases[:, o - 14], 0), s.caps, s.k)
    if policy == "census":
        return proportional(p.demand[:, o], s.caps, s.k)
    if policy == "excess":
        # by current excess; units the excess counties can't take go out by census
        first, left = proportional(np.maximum(p.demand[:, o] - s.normal, 0), s.caps, s.k)
        more, left = proportional(p.demand[:, o], s.caps - first, left)
        return first + more, left
    if policy in ("d_lit", "d_cal"):
        share = cfg.allocate.ventilated_share_2020 if policy == "d_lit" else ctx.d_cal_share
        projected = growth_projection(p, o, held, share, cfg.allocate.stay_days_2020)
        return greedy(projected[None], s.normal, s.caps, s.k, s.weights)
    if policy == "oracle":
        return greedy(p.demand[:, held][None], s.normal, s.caps, s.k, s.weights)
    model = "glm" if policy == "scenarios_glm" else ctx.chosen
    ens = forecast.scenarios(fc, cfg, model, decision)
    if policy == "point":
        return greedy(np.median(ens, axis=0)[None], s.normal, s.caps, s.k, s.weights)
    if policy in ("scenarios", "scenarios_glm"):
        return greedy(ens, s.normal, s.caps, s.k, s.weights)
    raise ValueError(f"unknown policy {policy!r}")


def place_window(
    s: Setting, ctx: Context, policies: tuple[str, ...] = POLICIES + POST_HOC
) -> pl.DataFrame:
    """Placements for every decision of a window: one row per policy, decision, county."""
    rows: list[dict[str, Any]] = []
    for t in s.window.decisions:
        for policy in policies:
            x, unplaced = decide(policy, t, s, ctx)
            if x.sum() + unplaced != s.k or (x > s.caps).any() or (x < 0).any():
                raise ValueError(f"{policy} broke a constraint on {t}")
            for county, units in zip(ctx.panel.counties, x.tolist(), strict=True):
                rows.append(
                    {
                        "window": s.window.name,
                        "decision": t,
                        "policy": policy,
                        "county": county,
                        "units": units,
                        "unplaced": unplaced,
                    }
                )
    return pl.DataFrame(rows)
