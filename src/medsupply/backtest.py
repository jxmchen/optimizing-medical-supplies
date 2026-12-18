"""Realized unmet ICU demand under each policy, the H1 test, and the sensitivity runs.

Analysis plan, section 7, with the clarifications in deviation 5. This is the
only stage that scores a placement against the demand that actually happened.
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass
from datetime import date
from typing import Any

import numpy as np
import polars as pl
from numpy.typing import NDArray

from . import allocate, capacity, config, forecast
from .allocate import Context, Setting, Units
from .forecast import Array

NONE = "none"  # no surge units: a reference, not a policy
FILLED = "point_filled"  # (e) with its idle units placed by census: a decomposition device
REFERENCES = (NONE, FILLED)
LABELS = {
    **allocate.LABELS,
    NONE: "no surge units (reference)",
    FILLED: "(e) with its idle units placed by census (reference)",
}
SIGN_FLIP_MAX_WEEKS = 20


# ---------------------------------------------------------------- outcomes


def fill_idle(x: Units, left: int, decision: date, s: Setting, ctx: Context) -> Units:
    """Hand `left` unplaced units out by current ICU census among counties with room."""
    o = ctx.panel.at(forecast.last_observed(ctx.cfg, decision))
    more, _ = allocate.proportional(ctx.panel.demand[:, o], s.caps - x, left)
    return x + more


def with_references(placed: pl.DataFrame, s: Setting, ctx: Context) -> pl.DataFrame:
    """Add the no-units and (e)-filled rows to a window's placements."""
    rows: list[pl.DataFrame] = [placed]
    counties = ctx.panel.counties
    for t in s.window.decisions:
        point = placed.filter((pl.col("policy") == "point") & (pl.col("decision") == t))
        x = _units(point, counties)
        left = int(point["unplaced"][0])
        filled = fill_idle(x, left, t, s, ctx)
        for policy, units in ((NONE, np.zeros_like(x)), (FILLED, filled)):
            rows.append(
                pl.DataFrame(
                    {
                        "window": s.window.name,
                        "decision": t,
                        "policy": policy,
                        "county": counties,
                        "units": units.tolist(),
                        "unplaced": s.k - int(units.sum()),
                    }
                )
            )
    return pl.concat(rows, how="vertical_relaxed")


def _units(rows: pl.DataFrame, counties: list[str]) -> Units:
    rows = rows.sort("county")
    if rows["county"].to_list() != counties:
        raise ValueError("a placement does not list every county once")
    return rows["units"].to_numpy().astype(np.int64)


def above_median(svi: Array) -> NDArray[np.bool_]:
    """Counties strictly above the median SVI percentile."""
    return np.asarray(svi > np.median(svi))


def outcomes(placed: pl.DataFrame, s: Setting, ctx: Context, svi: Array) -> pl.DataFrame:
    """Realized unmet patient-days for every policy and decision of one window."""
    p = ctx.panel
    high = above_median(svi)
    rows: list[dict[str, Any]] = []
    for (policy, t), part in placed.group_by("policy", "decision", maintain_order=True):
        decision = t if isinstance(t, date) else date.fromisoformat(str(t))
        x = _units(part, p.counties)
        demand = p.demand[:, allocate.held_indices(ctx, s, decision)]
        if np.isnan(demand).any():
            raise ValueError(f"demand is missing on a held day of {decision}")
        per = np.maximum(demand - s.normal[:, None] - x[:, None], 0.0).sum(axis=1)
        rows.append(
            {
                "window": s.window.name,
                "policy": str(policy),
                "decision": decision,
                "unmet": float(per.sum()),
                "unmet_weighted": float((per * s.weights).sum()),
                "unmet_high_svi": float(per[high].sum()),
                "units_placed": int(x.sum()),
                "unplaced": s.k - int(x.sum()),
            }
        )
    return pl.DataFrame(rows).sort("policy", "decision")


# ---------------------------------------------------------------- tests


def weekly(out: pl.DataFrame, column: str = "unmet") -> dict[str, Array]:
    """Policy -> weekly outcomes in decision order, for one run and window."""
    got: dict[str, Array] = {}
    weeks: set[tuple[date, ...]] = set()
    for (policy,), part in out.sort("decision").group_by("policy", maintain_order=True):
        got[str(policy)] = part[column].to_numpy().astype(np.float64)
        weeks.add(tuple(part["decision"].to_list()))
    if len(weeks) != 1:
        raise ValueError("policies cover different weeks")
    return got


def best_simple(totals: dict[str, float]) -> str:
    """The simple rule with the lowest total; ties to the earlier rule."""
    return min(allocate.SIMPLE, key=lambda r: (totals[r], allocate.SIMPLE.index(r)))


def block_resamples(n: int, block: int, reps: int, seed: int) -> NDArray[np.int64]:
    """(reps, n) week indices from a moving-block bootstrap (deviation 5)."""
    if n < block:
        raise ValueError("fewer weeks than one block")
    rng = np.random.default_rng([seed, n])
    starts = rng.integers(0, n - block + 1, size=(reps, math.ceil(n / block)))
    idx = (starts[:, :, None] + np.arange(block)[None, None, :]).reshape(reps, -1)
    return np.asarray(idx[:, :n], dtype=np.int64)


def sign_flip(d: Array) -> tuple[float, float]:
    """Exact sign-flip test of the sum of `d`: one-sided p (sum this low or lower)
    and two-sided p (|sum| this large or larger)."""
    n = len(d)
    if n > SIGN_FLIP_MAX_WEEKS:
        raise ValueError("too many weeks for an exact sign-flip test")
    signs = np.array(list(itertools.product((1.0, -1.0), repeat=n)))
    sums = signs @ np.abs(d)
    observed = float(d.sum())
    tol = 1e-9 * max(1.0, float(np.abs(d).sum()))
    return (
        float(np.mean(sums <= observed + tol)),
        float(np.mean(np.abs(sums) >= abs(observed) - tol)),
    )


@dataclass(frozen=True)
class Interval:
    estimate: float
    lo: float
    hi: float


def _interval(stat: Array, estimate: float, confidence: float) -> Interval:
    lo, hi = np.quantile(stat, [(1 - confidence) / 2, (1 + confidence) / 2])
    return Interval(estimate, float(lo), float(hi))


def difference(
    w: dict[str, Array], a: str, b: str, idx: NDArray[np.int64], conf: float
) -> Interval:
    """Total of a minus total of b, with its bootstrap interval."""
    d = w[a] - w[b]
    return _interval(d[idx].sum(axis=1), float(d.sum()), conf)


def versus_best_simple(
    w: dict[str, Array], policy: str, idx: NDArray[np.int64], conf: float
) -> tuple[Interval, str]:
    """Total of `policy` minus the best simple rule's, re-choosing the best in every resample."""
    totals = {r: float(w[r].sum()) for r in allocate.SIMPLE}
    best = best_simple(totals)
    simple = np.stack([w[r][idx].sum(axis=1) for r in allocate.SIMPLE])  # (rules, reps)
    stat = w[policy][idx].sum(axis=1) - simple.min(axis=0)
    return _interval(stat, float(w[policy].sum()) - totals[best], conf), best


def compare(out: pl.DataFrame, cfg: config.Config) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Every comparison of section 7 for one run and window: rows for the table,
    and the H1 summary (whose verdict counts only for the primary run and window)."""
    w = weekly(out)
    n = len(next(iter(w.values())))
    b = cfg.backtest
    idx = block_resamples(n, b.block_weeks, b.bootstrap, cfg.run.seed)
    rows: list[dict[str, Any]] = []

    def add(name: str, iv: Interval, best: str | None = None) -> None:
        rows.append(
            {"comparison": name, "estimate": iv.estimate, "lo": iv.lo, "hi": iv.hi, "best": best}
        )

    h1, best = versus_best_simple(w, "scenarios", idx, b.confidence)
    add("scenarios - best simple", h1, best)
    glm, best_glm = versus_best_simple(w, "scenarios_glm", idx, b.confidence)
    add("scenarios_glm - best simple", glm, best_glm)
    for a, c in (
        ("scenarios", "point"),
        ("scenarios", FILLED),
        (FILLED, "point"),
        ("scenarios", "d_cal"),
        ("scenarios", "d_lit"),
        ("scenarios", "oracle"),
        ("scenarios_glm", "scenarios"),
    ):
        add(f"{a} - {c}", difference(w, a, c, idx, b.confidence))
    totals = {k: float(v.sum()) for k, v in w.items()}
    room = totals[best] - totals["oracle"]
    d = w["scenarios"] - w[best]
    p_one, p_two = sign_flip(d)
    summary = {
        "weeks": n,
        "best_simple": best,
        "estimate": h1.estimate,
        "lo": h1.lo,
        "hi": h1.hi,
        "interval_below_zero": h1.hi < 0,
        "sign_flip_p_one_sided": p_one,
        "sign_flip_p_two_sided": p_two,
        "weeks_scenarios_lower": int((d < 0).sum()),
        "weeks_tied": int((d == 0).sum()),
        "weeks_scenarios_higher": int((d > 0).sum()),
        # both 2020 variants saturate every cap, so the tie rule alone places their units
        "d_lit_equals_d_cal": bool(np.array_equal(w["d_lit"], w["d_cal"]) and w["d_lit"].sum() > 0),
        "gap_closed": (totals[best] - totals["scenarios"]) / room if room > 0 else None,
        "gap_closed_glm": (totals[best] - totals["scenarios_glm"]) / room if room > 0 else None,
        "idle_share_of_point_gap": (
            (totals["point"] - totals[FILLED]) / (totals["point"] - totals["scenarios"])
            if totals["point"] != totals["scenarios"]
            else None
        ),
        "totals": totals,
    }
    return rows, summary


# ---------------------------------------------------------------- runs


@dataclass(frozen=True)
class Run:
    """One setting of the backtest: the primary run or a one-change sensitivity run."""

    name: str
    k_share: float
    lead_days: int
    equity_lambda: float = 0.0
    baseline_days: int | None = None
    demand: str = "demand"
    licensed: bool = False


def runs(cfg: config.Config) -> list[Run]:
    """The primary run first, then each sensitivity run of section 7 (deviation 5)."""
    a = cfg.allocate
    k, lead = a.primary_k_share, a.lead_days
    out = [Run("primary", k, lead)]
    out += [Run(f"k_share {s:g}", s, lead) for s in a.k_shares if s != k]
    out += [Run(f"lead {d}", k, d) for d in a.lead_days_alt]
    out += [Run(f"lambda {x:g}", k, lead, equity_lambda=x) for x in a.equity_lambdas if x != 0]
    out.append(Run("confirmed only", k, lead, demand="demand_confirmed"))
    out += [
        Run(f"baseline {d}", k, lead, baseline_days=d)
        for d in (28, 112)
        if d != cfg.capacity.baseline_days
    ]
    out.append(Run("licensed beds", k, lead, licensed=True))
    return out


def licensed_capacity(
    daily: pl.DataFrame, counties: pl.DataFrame, window: capacity.Window, cfg: config.Config,
    names: list[str],
) -> pl.DataFrame:  # fmt: skip
    """C_i = licensed ICU beds x the statewide median share free for COVID patients
    over the window's baseline (deviation 5)."""
    lo, hi = window.baseline(cfg.capacity.baseline_days)
    lic = counties.filter(pl.col("county").is_in(names)).select("county", "icu_licensed")
    if lic.height != len(names) or lic["icu_licensed"].null_count():
        raise ValueError("every county needs a licensed ICU bed count")
    total = float(lic["icu_licensed"].sum())
    base = daily.filter(pl.col("date").is_between(lo, hi) & pl.col("county").is_in(names))
    per_day = base.group_by("date").agg(
        (pl.col("demand") + pl.col("icu_available")).sum().alias("room"),
        (pl.col("demand").is_not_null() & pl.col("icu_available").is_not_null())
        .sum()
        .alias("reporting"),
    )
    complete = per_day.filter(pl.col("reporting") == len(names))
    if complete.is_empty():
        raise ValueError(f"no complete baseline day for {window.name}")
    share = float(np.median(complete["room"].to_numpy() / total))
    return lic.select(
        "county", (pl.col("icu_licensed").cast(pl.Float64) * share).alias("capacity")
    ).sort("county")
