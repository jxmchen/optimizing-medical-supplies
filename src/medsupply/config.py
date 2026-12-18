"""Settings: read from configs/default.toml into typed, frozen objects.

The TOML file is the single source of truth. Loading checks every key, its
type and its range, so a typo or an impossible value fails at start-up
instead of halfway through a run. Overrides go through the same checks.
"""

from __future__ import annotations

import itertools
import os
import tomllib
from dataclasses import dataclass, fields, replace
from datetime import date, timedelta
from pathlib import Path
from typing import Any, get_type_hints

PROJECT_ROOT = Path(__file__).resolve().parents[2]
# environment overrides, for CI's smoke run and for trying other settings without
# touching the saved results under data/
CONFIG_FILE = Path(os.environ.get("MEDSUPPLY_CONFIG", PROJECT_ROOT / "configs" / "default.toml"))
DATA_DIR = Path(os.environ.get("MEDSUPPLY_DATA_DIR", PROJECT_ROOT / "data"))
RUNS_DIR = DATA_DIR / "runs"
DOCS_DIR = PROJECT_ROOT / "docs"
# The first day of the CDPH county hospital data.
DATA_START = date(2020, 3, 27)


class ConfigError(ValueError):
    """The settings file is missing a key, has a wrong type, or an impossible value."""


@dataclass(frozen=True)
class RunConfig:
    seed: int


@dataclass(frozen=True)
class PeriodsConfig:
    """Development period and test windows (weekly decision dates)."""

    dev_start: str
    dev_end: str
    dev_score_start: str
    primary_start: str
    primary_end: str
    secondary_starts: tuple[str, ...]
    secondary_ends: tuple[str, ...]

    def windows(self) -> dict[str, tuple[date, date]]:
        """Test windows by name: primary first, then secondary-1, secondary-2, ..."""
        out = {"primary": (_iso(self.primary_start), _iso(self.primary_end))}
        for i, (s, e) in enumerate(zip(self.secondary_starts, self.secondary_ends, strict=True)):
            out[f"secondary-{i + 1}"] = (_iso(s), _iso(e))
        return out


@dataclass(frozen=True)
class CapacityConfig:
    baseline_days: int


@dataclass(frozen=True)
class ForecastConfig:
    history_days: int
    scenarios: int
    shrink_n0: float
    report_lag_days: int


@dataclass(frozen=True)
class AllocateConfig:
    k_shares: tuple[float, ...]
    primary_k_share: float
    lead_days: int
    lead_days_alt: tuple[int, ...]
    hold_days: int
    cap_ratio: float
    equity_lambdas: tuple[float, ...]
    ventilated_share_2020: float
    stay_days_2020: int


@dataclass(frozen=True)
class BacktestConfig:
    bootstrap: int
    block_weeks: int
    confidence: float


@dataclass(frozen=True)
class Config:
    run: RunConfig
    periods: PeriodsConfig
    capacity: CapacityConfig
    forecast: ForecastConfig
    allocate: AllocateConfig
    backtest: BacktestConfig

    def with_overrides(self, section: str, **values: Any) -> Config:
        """A checked copy with some values in one section replaced."""
        names = {f.name for f in fields(self)}
        if section not in names:
            raise ConfigError(f"unknown section [{section}]")
        current = getattr(self, section)
        cls = type(current)
        unknown = set(values) - {f.name for f in fields(cls)}
        if unknown:
            raise ConfigError(f"unknown [{section}] settings: {sorted(unknown)}")
        for name, value in values.items():
            _check_type(cls, section, name, value)
        converted = {k: _convert(cls, k, v) for k, v in values.items()}
        cfg = replace(self, **{section: replace(current, **converted)})
        _check_ranges(cfg)
        return cfg

    def as_dict(self) -> dict[str, dict[str, Any]]:
        return {
            section.name: {
                f.name: _plain(getattr(getattr(self, section.name), f.name))
                for f in fields(getattr(self, section.name))
            }
            for section in fields(self)
        }


def _iso(text: str) -> date:
    return date.fromisoformat(text)


def _plain(value: Any) -> Any:
    return list(value) if isinstance(value, tuple) else value


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_number(value: Any) -> bool:
    return isinstance(value, int | float) and not isinstance(value, bool)


def _check_type(cls: type, section: str, name: str, value: Any) -> None:
    hint = get_type_hints(cls)[name]
    ok: bool
    if hint is int:
        ok = _is_int(value)
    elif hint is float:
        ok = _is_number(value)
    elif hint is str:
        ok = isinstance(value, str)
    elif hint == tuple[float, ...]:
        ok = isinstance(value, list | tuple) and all(_is_number(v) for v in value)
    elif hint == tuple[int, ...]:
        ok = isinstance(value, list | tuple) and all(_is_int(v) for v in value)
    elif hint == tuple[str, ...]:
        ok = isinstance(value, list | tuple) and all(isinstance(v, str) for v in value)
    else:  # pragma: no cover - a new field type needs a rule here
        raise TypeError(f"no type rule for {hint}")
    if not ok:
        raise ConfigError(f"[{section}] {name} = {value!r} has the wrong type ({hint})")


def _convert(cls: type, name: str, value: Any) -> Any:
    hint = get_type_hints(cls)[name]
    if hint is float:
        return float(value)
    if hint == tuple[float, ...]:
        return tuple(float(v) for v in value)
    if hint in (tuple[int, ...], tuple[str, ...]):
        return tuple(value)
    return value


def _section(cls: type, raw: dict[str, Any], name: str) -> Any:
    if name not in raw:
        raise ConfigError(f"config is missing the [{name}] section")
    values = raw[name]
    if not isinstance(values, dict):
        raise ConfigError(f"[{name}] must be a section, not {values!r}")
    expected = {f.name for f in fields(cls)}
    missing, extra = expected - set(values), set(values) - expected
    if missing or extra:
        raise ConfigError(f"[{name}]: missing {sorted(missing)}, unknown {sorted(extra)}")
    for key, value in values.items():
        _check_type(cls, name, key, value)
    return cls(**{k: _convert(cls, k, v) for k, v in values.items()})


def _date_problems(p: PeriodsConfig, baseline_days: int, lag_days: int) -> list[str]:
    texts = [p.dev_start, p.dev_end, p.dev_score_start, p.primary_start, p.primary_end]
    texts += [*p.secondary_starts, *p.secondary_ends]
    try:
        for text in texts:
            date.fromisoformat(text)
    except ValueError:
        return ["[periods] dates must be YYYY-MM-DD"]
    if len(p.secondary_starts) != len(p.secondary_ends):
        return ["[periods] secondary_starts and secondary_ends need the same length"]
    problems = []
    if not _iso(p.dev_start) < _iso(p.dev_score_start) <= _iso(p.dev_end) < _iso(p.primary_start):
        problems.append(
            "[periods] dev_start < dev_score_start <= dev_end < primary_start is required"
        )
    if _iso(p.dev_start) < DATA_START:
        problems.append(f"[periods] dev_start is before the data starts ({DATA_START})")
    windows = list(p.windows().items())
    for (name, (_, end)), (later, (start, _)) in itertools.pairwise(windows):
        if start <= end:
            problems.append(f"[periods] {later} must start after {name} ends")
    for name, (start, end) in windows:
        first_baseline_day = start - timedelta(days=lag_days + baseline_days - 1)
        if first_baseline_day < DATA_START:
            problems.append(f"[periods] {name} capacity baseline starts before the data")
        if start > end:
            problems.append(f"[periods] {name} window starts after it ends")
        if start.weekday() != 0 or end.weekday() != 0:
            problems.append(f"[periods] {name} window must start and end on a Monday")
        if start <= _iso(p.dev_end):
            problems.append(f"[periods] {name} window overlaps the development period")
    return problems


def _check_ranges(cfg: Config) -> None:
    c, f, a, b = cfg.capacity, cfg.forecast, cfg.allocate, cfg.backtest
    problems = _date_problems(cfg.periods, c.baseline_days, f.report_lag_days)
    problems += [
        msg
        for bad, msg in [
            (not 0 <= cfg.run.seed < 2**32, "[run] seed must be in [0, 2**32)"),
            (not 7 <= c.baseline_days <= 365, "[capacity] baseline_days must be 7 to 365"),
            (not 3 <= f.history_days <= 90, "[forecast] history_days must be 3 to 90"),
            (f.scenarios < 50, "[forecast] scenarios must be at least 50"),
            (f.shrink_n0 < 0, "[forecast] shrink_n0 can't be negative"),
            (not 0 <= f.report_lag_days <= 14, "[forecast] report_lag_days must be 0 to 14"),
            (
                not a.k_shares or not all(0 < k <= 1 for k in a.k_shares),
                "[allocate] k_shares must be in (0, 1]",
            ),
            (
                a.primary_k_share not in a.k_shares,
                "[allocate] primary_k_share must be one of k_shares",
            ),
            (
                not all(0 <= d <= 28 for d in (a.lead_days, *a.lead_days_alt)),
                "[allocate] lead days must be 0 to 28",
            ),
            (a.lead_days in a.lead_days_alt, "[allocate] lead_days_alt repeats lead_days"),
            (not 1 <= a.hold_days <= 28, "[allocate] hold_days must be 1 to 28"),
            (a.cap_ratio <= 0, "[allocate] cap_ratio must be positive"),
            (
                0.0 not in a.equity_lambdas or min(a.equity_lambdas) < 0,
                "[allocate] equity_lambdas need 0 and no negatives",
            ),
            (
                not 0 < a.ventilated_share_2020 <= 1,
                "[allocate] ventilated_share_2020 must be in (0, 1]",
            ),
            (not 1 <= a.stay_days_2020 <= 60, "[allocate] stay_days_2020 must be 1 to 60"),
            (
                any(len(set(v)) != len(v) for v in (a.k_shares, a.lead_days_alt, a.equity_lambdas)),
                "[allocate] lists can't repeat a value",
            ),
            (b.bootstrap < 100, "[backtest] bootstrap needs at least 100 resamples"),
            (not 1 <= b.block_weeks <= 8, "[backtest] block_weeks must be 1 to 8"),
            (not 0.5 < b.confidence < 1, "[backtest] confidence must be in (0.5, 1)"),
        ]
        if bad
    ]
    if problems:
        raise ConfigError("implausible settings: " + "; ".join(problems))


def load(path: Path = CONFIG_FILE) -> Config:
    try:
        with path.open("rb") as fh:
            raw = tomllib.load(fh)
    except tomllib.TOMLDecodeError as e:
        raise ConfigError(f"{path} isn't valid TOML: {e}") from e
    sections = {f.name: get_type_hints(Config)[f.name] for f in fields(Config)}
    extra = set(raw) - set(sections)
    if extra:
        raise ConfigError(f"unknown sections: {sorted(extra)}")
    cfg = Config(**{name: _section(cls, raw, name) for name, cls in sections.items()})
    _check_ranges(cfg)
    return cfg
