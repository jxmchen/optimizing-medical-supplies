"""County ICU demand forecasts, scenarios from past errors, and their scores.

Analysis plan, section 5, with the clarifications in deviation 3. Three models
forecast log1p(demand) at every daily origin; each origin's errors become a
scenario matrix (counties x horizons) for later decisions; the model with the
lowest development CRPS is the one the allocation stage uses.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta
from typing import Any

import numpy as np
import polars as pl
from numpy.typing import NDArray

from . import capacity, config

Array = NDArray[np.float64]

MODELS = ("persistence", "local_trend", "glm")
MIN_TRAINING_ORIGINS = 7
RIDGE = 1e-6


@dataclass(frozen=True)
class Panel:
    """Dense county x day arrays from DATA_START to the last day of data."""

    counties: list[str]
    start: date
    demand: Array  # (counties, days); NaN where missing
    cases: Array  # cumulative cases
    population: Array  # (counties,)
    demand_column: str = "demand"  # "demand_confirmed" for the confirmed-only analysis

    @property
    def days(self) -> int:
        return int(self.demand.shape[1])

    def at(self, day: date) -> int:
        return (day - self.start).days

    def day(self, index: int) -> date:
        return self.start + timedelta(days=index)


def panel(daily: pl.DataFrame, counties: pl.DataFrame, demand: str = "demand") -> Panel:
    names = sorted(daily["county"].unique().to_list())
    start = daily["date"].min()
    end = daily["date"].max()
    if not isinstance(start, date) or not isinstance(end, date):
        raise ValueError("the daily table has no dates")
    grid = pl.DataFrame({"county": names}).join(
        pl.DataFrame({"date": pl.date_range(start, end, eager=True)}), how="cross"
    )
    full = grid.join(
        daily.select("county", "date", demand, "cases"), on=["county", "date"], how="left"
    )
    full = full.sort("county", "date")
    shape = (len(names), (end - start).days + 1)
    pop = (
        pl.DataFrame({"county": names})
        .join(counties.select("county", "population"), on="county", how="left")["population"]
        .cast(pl.Float64)
        .to_numpy()
    )
    if np.isnan(pop).any() or (pop <= 0).any():
        raise ValueError("every county needs a population")
    return Panel(
        names,
        start,
        full[demand].cast(pl.Float64).fill_null(np.nan).to_numpy().reshape(shape),
        full["cases"].cast(pl.Float64).fill_null(np.nan).to_numpy().reshape(shape),
        pop,
        demand,
    )


# ---------------------------------------------------------------- dates


def horizons(cfg: config.Config, lead_days: int) -> NDArray[np.int64]:
    """Days from the last observed date to each held day: lead+lag ... lead+lag+hold-1."""
    first = lead_days + cfg.forecast.report_lag_days
    return np.arange(first, first + cfg.allocate.hold_days, dtype=np.int64)


def first_origin(cfg: config.Config) -> date:
    return date.fromisoformat(cfg.periods.dev_start) + timedelta(days=cfg.forecast.history_days - 1)


def origins(cfg: config.Config, p: Panel, lead_days: int) -> list[date]:
    """Every daily origin whose whole horizon lies within the data."""
    last = p.day(p.days - 1) - timedelta(days=int(horizons(cfg, lead_days)[-1]))
    o, out = first_origin(cfg), []
    while o <= last:
        out.append(o)
        o += timedelta(days=1)
    return out


def last_observed(cfg: config.Config, decision: date) -> date:
    return decision - timedelta(days=cfg.forecast.report_lag_days)


def in_pool(cfg: config.Config, origin: date, decision: date, lead_days: int) -> bool:
    """An origin's errors may be used at a decision once its last horizon was observed."""
    return origin + timedelta(days=int(horizons(cfg, lead_days)[-1])) <= last_observed(
        cfg, decision
    )


def dev_decisions(cfg: config.Config) -> list[date]:
    d = date.fromisoformat(cfg.periods.dev_score_start)
    end = date.fromisoformat(cfg.periods.dev_end)
    out = []
    while d <= end:
        out.append(d)
        d += timedelta(days=7)
    return out


def scored_decisions(cfg: config.Config) -> dict[str, list[date]]:
    """Decision dates by period: development, then each test window."""
    out = {"development": dev_decisions(cfg)}
    for w in capacity.windows(cfg):
        out[w.name] = w.decisions
    return out


# ---------------------------------------------------------------- features


def _slopes(y: Array) -> tuple[Array, Array]:
    """Least-squares slope and fitted value at the last point, along the last axis."""
    n = y.shape[-1]
    t = np.arange(n, dtype=np.float64) - (n - 1) / 2
    mean = y.mean(axis=-1)
    slope = (y * t).sum(axis=-1) / (t * t).sum()
    return slope, mean + slope * t[-1]


def state_rate(p: Panel, o: int, history: int) -> float:
    total = np.log1p(p.demand[:, o - history + 1 : o + 1].sum(axis=0))
    return float(_slopes(total)[0])


def features(p: Panel, o: int, history: int) -> Array:
    """The GLM's features for every county at origin index o (deviation 3)."""
    d = np.log1p(p.demand[:, : o + 1])
    per = 1e5 / p.population
    c7 = np.maximum(p.cases[:, o] - p.cases[:, o - 7], 0) * per
    c14 = np.maximum(p.cases[:, o] - p.cases[:, o - 14], 0) * per
    prior7 = np.maximum(c14 - c7, 0)
    n = len(p.counties)
    return np.column_stack(
        [
            np.ones(n),
            d[:, o],
            d[:, o] - d[:, o - 7],
            d[:, o] - d[:, o - history + 1],
            np.log1p(c7),
            np.log1p(c14),
            np.log1p(c7) - np.log1p(prior7),
            np.full(n, state_rate(p, o, history)),
        ]
    )


# ---------------------------------------------------------------- models


def _cap(p: Panel, o: int) -> float:
    return 2.0 * float(np.nanmax(p.demand[:, : o + 1]))


def persistence(p: Panel, o: int, hs: NDArray[np.int64]) -> Array:
    return np.repeat(np.log1p(p.demand[:, o])[:, None], len(hs), axis=1)


def local_trend(p: Panel, o: int, hs: NDArray[np.int64], history: int, n0: float) -> Array:
    window = p.demand[:, o - history + 1 : o + 1]
    rate, level = _slopes(np.log1p(window))
    size = window.mean(axis=1)
    shrunk = (size * rate + n0 * state_rate(p, o, history)) / (size + n0)
    return np.maximum(level[:, None] + shrunk[:, None] * hs[None, :], 0.0)


def irls(
    X: Array, y: Array, alpha: float, beta: Array | None = None, iters: int = 50, tol: float = 1e-9
) -> tuple[Array, bool]:
    """Negative-binomial (NB2, log link) regression with fixed alpha; alpha = 0 is Poisson.
    Returns the coefficients and whether they converged within `iters`."""
    if beta is None:
        beta = np.zeros(X.shape[1])
        beta[0] = np.log(max(float(y.mean()), 1e-3))
    ridge = RIDGE * np.eye(X.shape[1])
    for _ in range(iters):
        eta = np.clip(X @ beta, -30, 30)
        mu = np.exp(eta)
        w = mu / (1 + alpha * mu)
        z = eta + (y - mu) / mu
        XtW = X.T * w
        new = np.linalg.solve(XtW @ X + ridge, XtW @ z)
        if np.max(np.abs(new - beta)) < tol:
            return new, True
        beta = new
    return beta, False


def fit_nb(X: Array, y: Array, beta: Array | None = None) -> tuple[Array, float, bool]:
    """Poisson fit, moment estimate of alpha, then the NB fit (deviation 3).
    Returns the coefficients, alpha and whether both fits converged."""
    b, ok_poisson = irls(X, y, 0.0, beta)
    mu = np.exp(np.clip(X @ b, -30, 30))
    alpha = max(0.0, float(((y - mu) ** 2 - mu).sum() / (mu**2).sum()))
    b, ok = irls(X, y, alpha, b)
    return b, alpha, ok_poisson and ok


@dataclass
class Forecasts:
    """Log1p point forecasts and errors at every origin, for one lead."""

    lead_days: int
    origins: list[date]
    horizons: NDArray[np.int64]
    counties: list[str]
    log_forecast: dict[str, Array]  # model -> (origins, counties, horizons)
    log_actual: Array  # (origins, counties, horizons)
    capped: dict[str, int]
    unconverged: int = 0

    def __post_init__(self) -> None:
        if [(o - self.origins[0]).days for o in self.origins] != list(range(len(self.origins))):
            raise ValueError("forecast origins must be consecutive days")

    def index(self, origin: date) -> int:
        k = (origin - self.origins[0]).days
        if not 0 <= k < len(self.origins):
            raise ValueError(f"no forecast origin {origin}")
        return k

    def errors(self, model: str) -> Array:
        return self.log_actual - self.log_forecast[model]


def make(p: Panel, cfg: config.Config, lead_days: int) -> Forecasts:
    hs = horizons(cfg, lead_days)
    os_ = origins(cfg, p, lead_days)
    idx = [p.at(o) for o in os_]
    hist, n0 = cfg.forecast.history_days, cfg.forecast.shrink_n0
    n_o, n_c, n_h = len(os_), len(p.counties), len(hs)
    actual = np.full((n_o, n_c, n_h), np.nan)
    for k, o in enumerate(idx):
        actual[k] = np.log1p(p.demand[:, o + hs])
    if np.isnan(actual).any():
        raise ValueError("demand is missing on a forecast target day")
    X = np.stack([features(p, o, hist) for o in idx])  # (origins, counties, features)
    if np.isnan(X).any():
        raise ValueError("a GLM feature is missing at a forecast origin")
    raw: dict[str, Array] = {
        "persistence": np.stack([persistence(p, o, hs) for o in idx]),
        "local_trend": np.stack([local_trend(p, o, hs, hist, n0) for o in idx]),
        "glm": np.full((n_o, n_c, n_h), np.nan),
    }
    y = np.expm1(actual)
    # the GLM starts at the first origin where every horizon has enough training origins
    start = int(hs[-1]) - 1 + MIN_TRAINING_ORIGINS
    unconverged = 0
    for j, h in enumerate(hs):
        beta: Array | None = None  # each fit starts from the previous origin's coefficients
        for k in range(start, n_o):
            train = k - int(h) + 1  # origins 0 .. k-h have their target observed by origin k
            Xt = X[:train].reshape(-1, X.shape[2])
            beta, _, ok = fit_nb(Xt, y[:train, :, j].reshape(-1), beta)
            unconverged += not ok
            raw["glm"][k, :, j] = np.log1p(np.exp(np.clip(X[k] @ beta, -30, 30)))
    for m, f in raw.items():
        gaps = np.isnan(f).any(axis=(1, 2))
        allowed = np.arange(n_o) < (start if m == "glm" else 0)
        if (gaps != allowed).any():
            raise ValueError(f"{m} has missing forecasts where it should have one")
    out: dict[str, Array] = {}
    capped: dict[str, int] = {}
    for m, f in raw.items():
        caps = np.log1p(np.array([_cap(p, o) for o in idx]))[:, None, None]
        capped[m] = int(np.nansum(f > caps))
        out[m] = np.minimum(f, caps)
    return Forecasts(lead_days, os_, hs, p.counties, out, actual, capped, unconverged)


# ---------------------------------------------------------------- scenarios and scores


def pool(fc: Forecasts, cfg: config.Config, model: str, decision: date) -> NDArray[np.int64]:
    """Indices of the origins whose errors a decision may draw on (non-missing)."""
    ok = [
        k
        for k, o in enumerate(fc.origins)
        if in_pool(cfg, o, decision, fc.lead_days) and not np.isnan(fc.log_forecast[model][k]).any()
    ]
    return np.array(ok, dtype=np.int64)


def scenarios(fc: Forecasts, cfg: config.Config, model: str, decision: date) -> Array:
    """(scenarios, counties, horizons) demand counts for the held days of a decision."""
    k = fc.index(last_observed(cfg, decision))
    point = fc.log_forecast[model][k]
    if np.isnan(point).any():
        raise ValueError(f"{model} has no forecast for {decision}")
    available = pool(fc, cfg, model, decision)
    if len(available) == 0:
        raise ValueError(f"{model} has no past errors at {decision}")
    rng = np.random.default_rng([cfg.run.seed, decision.toordinal(), fc.lead_days])
    drawn = available[rng.integers(0, len(available), cfg.forecast.scenarios)]
    out: Array = np.maximum(np.expm1(point[None] + fc.errors(model)[drawn]), 0.0)
    return out


def crps(ensemble: Array, actual: Array) -> Array:
    """Exact CRPS of an ensemble (first axis) for each actual value."""
    x = np.sort(ensemble, axis=0)
    s = x.shape[0]
    first = np.abs(x - actual[None]).mean(axis=0)
    weights = (2 * np.arange(1, s + 1) - s - 1).reshape((s,) + (1,) * actual.ndim)
    spread = (weights * x).sum(axis=0) / (s * s)  # = 1/2 E|X - X'|
    return np.asarray(first - spread, dtype=np.float64)


def covered(ensemble: Array, actual: Array, level: float) -> Array:
    lo, hi = np.quantile(ensemble, [(1 - level) / 2, (1 + level) / 2], axis=0)
    return np.asarray((actual >= lo) & (actual <= hi), dtype=np.float64)


def score(fc: Forecasts, cfg: config.Config) -> pl.DataFrame:
    """CRPS and coverage for every model and scored decision date."""
    rows: list[dict[str, Any]] = []
    for period, decisions in scored_decisions(cfg).items():
        for t in decisions:
            k = fc.index(last_observed(cfg, t))
            actual = np.expm1(fc.log_actual[k])
            for m in MODELS:
                ens = scenarios(fc, cfg, m, t)
                rows.append(
                    {
                        "lead_days": fc.lead_days,
                        "period": period,
                        "decision": t,
                        "model": m,
                        "pool": len(pool(fc, cfg, m, t)),
                        "crps": float(crps(ens, actual).sum()),
                        "cover50": float(covered(ens, actual, 0.5).mean()),
                        "cover90": float(covered(ens, actual, 0.9).mean()),
                        # weighted by patients, so empty small-county cells don't flatter it
                        "cover90_patients": float(
                            (covered(ens, actual, 0.9) * actual).sum() / max(actual.sum(), 1.0)
                        ),
                        "abs_error_of_median": float(np.abs(np.median(ens, axis=0) - actual).sum()),
                    }
                )
    return pl.DataFrame(rows)


def choose(scores: pl.DataFrame, lead_days: int) -> str:
    """The model with the lowest total development CRPS at the given lead."""
    dev = (
        scores.filter((pl.col("period") == "development") & (pl.col("lead_days") == lead_days))
        .group_by("model")
        .agg(pl.col("crps").sum())
        .sort("crps", "model")
    )
    return str(dev["model"][0])


def table(fc: Forecasts) -> pl.DataFrame:
    """Long form of the forecasts for saving: one row per lead, model, origin, county, horizon."""
    n_o, n_c, n_h = fc.log_actual.shape
    base = {
        "origin": np.repeat(np.array(fc.origins, dtype="datetime64[D]"), n_c * n_h),
        "county": np.tile(np.repeat(np.array(fc.counties), n_h), n_o),
        "horizon": np.tile(fc.horizons, n_o * n_c),
        "log_actual": fc.log_actual.reshape(-1),
    }
    frames = [
        pl.DataFrame({**base, "log_forecast": fc.log_forecast[m].reshape(-1)}).with_columns(
            pl.lit(m).alias("model"), pl.lit(fc.lead_days).alias("lead_days")
        )
        for m in MODELS
    ]
    return pl.concat(frames).with_columns(pl.col("origin").cast(pl.Date))


def from_table(t: pl.DataFrame, lead_days: int) -> Forecasts:
    """Rebuild Forecasts for one lead from table()."""
    t = t.filter(pl.col("lead_days") == lead_days).sort("model", "origin", "county", "horizon")
    os_ = sorted(set(t["origin"].to_list()))
    counties = sorted(set(t["county"].to_list()))
    hs = np.array(sorted(set(t["horizon"].to_list())), dtype=np.int64)
    shape = (len(os_), len(counties), len(hs))
    fcs: dict[str, Array] = {}
    actual: Array | None = None
    for m in MODELS:
        part = t.filter(pl.col("model") == m)
        fcs[m] = part["log_forecast"].fill_null(np.nan).to_numpy().reshape(shape)
        actual = part["log_actual"].to_numpy().reshape(shape)
    if actual is None:
        raise ValueError("no forecasts saved")
    return Forecasts(lead_days, os_, hs, counties, fcs, actual, {})


QUANTILES = (0.05, 0.25, 0.5, 0.75, 0.95)


def fan(fc: Forecasts, cfg: config.Config, model: str, decisions: list[date]) -> pl.DataFrame:
    """Statewide demand on each held day: scenario quantiles (summed over counties
    within each scenario, so counties move together) and the actual count."""
    rows: list[dict[str, Any]] = []
    for t in decisions:
        k = fc.index(last_observed(cfg, t))
        state = scenarios(fc, cfg, model, t).sum(axis=1)  # (scenarios, horizons)
        qs = np.quantile(state, QUANTILES, axis=0)
        actual = np.expm1(fc.log_actual[k]).sum(axis=0)
        for j, h in enumerate(fc.horizons):
            rows.append(
                {
                    "model": model,
                    "decision": t,
                    "date": last_observed(cfg, t) + timedelta(days=int(h)),
                    **{f"q{round(q * 100):02d}": float(qs[i, j]) for i, q in enumerate(QUANTILES)},
                    "actual": float(actual[j]),
                }
            )
    return pl.DataFrame(rows)
