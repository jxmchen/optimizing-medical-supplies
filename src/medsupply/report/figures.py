"""Charts for the README and the notebook, each drawn for light and dark GitHub themes.

Design rules, the same in every chart:
- Color follows meaning: blue for ICU demand (the main measurement), orange for
  demand above capacity, gray for references (normal capacity, licensed beds).
  The palette is the one used across these rebuilds, checked for color-vision
  deficiency in both themes; marks are labeled directly and every number is
  also in docs/results.md.
- Strain (patients / normal capacity) is diverging around 1: blue below, gray
  at capacity, orange above.
- One x- and one y-axis per panel, 2px lines, >= 8px markers, a recessive grid.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

import matplotlib as mpl

mpl.use("Agg")  # files only, no window
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import matplotlib.transforms as transforms
import numpy as np
import polars as pl
from matplotlib.axes import Axes
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.figure import Figure
from matplotlib.ticker import FuncFormatter

from ..store import Results


@dataclass(frozen=True)
class Theme:
    name: str
    surface: str
    text: str
    text_secondary: str
    grid: str
    baseline: str
    blue: str
    orange: str
    aqua: str
    reference: str
    band: str  # background shading for the test windows


LIGHT = Theme(
    "light",
    "#ffffff",
    "#191919",
    "#666666",
    "#e7e7e7",
    "#c2c2c2",
    "#257de0",
    "#f47230",
    "#00b894",
    "#9c9c9c",
    "#f3f3f3",
)
DARK = Theme(
    "dark",
    "#191919",
    "#efefef",
    "#9c9c9c",
    "#303030",
    "#474747",
    "#338ced",
    "#e76624",
    "#00a888",
    "#7a7a7a",
    "#242424",
)
THEMES = (LIGHT, DARK)
DPI = 200  # the notebook lowers this to keep its file small

WINDOW_NAMES = {
    "primary": "Winter 2020\u201321 (primary test)",
    "secondary-1": "Delta",
    "secondary-2": "Omicron",
}


def minus(text: str) -> str:
    """Typographic minus signs before numbers; hyphens in words and ranges stay."""
    return re.sub(r"(?<![\w])-(?=\d)", "\u2212", text)


@contextmanager
def _figure(
    theme: Theme, width: float = 8.0, height: float = 4.2, ncols: int = 1
) -> Iterator[tuple[Figure, Any]]:
    with plt.rc_context(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "text.color": theme.text,
            "axes.labelcolor": theme.text_secondary,
            "xtick.color": theme.text_secondary,
            "ytick.color": theme.text_secondary,
            "axes.edgecolor": theme.baseline,
            "figure.facecolor": theme.surface,
            "axes.facecolor": theme.surface,
            "savefig.facecolor": theme.surface,
            "text.parse_math": False,
        }
    ):
        fig, axes = plt.subplots(1, ncols, figsize=(width, height), layout="constrained")
        for ax in np.atleast_1d(axes):
            ax.set_axisbelow(True)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
            ax.tick_params(length=0)
        try:
            yield fig, axes
        finally:
            plt.close(fig)


def _title(fig: Figure, ax: Axes, theme: Theme, title: str, subtitle: str) -> None:
    """Title and subtitle at the figure's left edge, a fixed distance above the plot."""
    ax.set_title(" ", pad=34)
    anchor = transforms.blended_transform_factory(fig.transFigure, ax.transAxes)
    styles: tuple[tuple[str, int, dict[str, Any]], ...] = (
        (title, 27, {"fontsize": 12.5, "fontweight": "bold", "color": theme.text}),
        (subtitle, 9, {"fontsize": 9.5, "color": theme.text_secondary}),
    )
    for text, offset, style in styles:
        note = ax.annotate(
            minus(text),
            xy=(0.012, 1),
            xycoords=anchor,
            xytext=(0, offset),
            textcoords="offset points",
            va="bottom",
            ha="left",
            annotation_clip=False,
            **style,
        )
        note.set_in_layout(False)


def _label(ax: Axes, theme: Theme, text: str, xy: tuple[Any, float], **kw: Any) -> None:
    style: dict[str, Any] = {
        "xytext": (6, 0),
        "textcoords": "offset points",
        "va": "center",
        "fontsize": 9,
        "color": theme.text,
    }
    ax.annotate(minus(text), xy, **(style | kw))


def _save(fig: Figure, out_dir: Path, stem: str, theme: Theme) -> Path:
    path = out_dir / (f"{stem}.png" if theme.name == "light" else f"{stem}-dark.png")
    fig.savefig(path, dpi=DPI)
    return path


def _thousands(x: float, _: object) -> str:
    return minus(f"{x:,.0f}")


def _num(value: Any) -> float:
    """A Polars scalar (sum, max, median) as a float; null as 0."""
    return 0.0 if value is None else float(value)


def _datenum(day: date) -> float:
    return float(mdates.date2num(day))  # type: ignore[no-untyped-call]


def _dates(ax: Axes, months: tuple[int, ...], fmt: str) -> None:
    locator: Any = mdates.MonthLocator(bymonth=months)  # type: ignore[no-untyped-call]
    formatter: Any = mdates.DateFormatter(fmt)  # type: ignore[no-untyped-call]
    ax.xaxis.set_major_locator(locator)
    ax.xaxis.set_major_formatter(formatter)


def _months(ax: Axes) -> None:
    _dates(ax, (1, 4, 7, 10), "%b\n%Y")


# --- the waves ------------------------------------------------------------------------


def statewide_chart(describe: Results, out_dir: Path, theme: Theme) -> Path:
    s = describe.tables["statewide"].sort("date")
    with _figure(theme, height=4.4) as (fig, ax):
        ax.grid(axis="y", color=theme.grid, linewidth=0.8)
        for name, info in describe.facts.items():
            lo, hi = date.fromisoformat(info["held_start"]), date.fromisoformat(info["held_end"])
            ax.axvspan(lo, hi, color=theme.band, zorder=0, linewidth=0)
            ax.hlines(
                info["normal_capacity"], lo, hi, color=theme.reference, linewidth=2,
                linestyles=(0, (4, 2)),
            )  # fmt: skip
            ax.annotate(
                f"{WINDOW_NAMES.get(name, name)}\n"
                f"{info['unmet_patient_days_no_units']:,.0f} patient-days\nover capacity",
                (lo, 1),
                xycoords=("data", "axes fraction"),
                xytext=(4, -4),
                textcoords="offset points",
                va="top",
                fontsize=8.5,
                color=theme.text_secondary,
            )
        ax.plot(s["date"], s["demand"], color=theme.blue, linewidth=2)
        first = next(iter(describe.facts.values()))
        _label(
            ax,
            theme,
            "normal capacity",
            (date.fromisoformat(first["held_end"]), first["normal_capacity"]),
            color=theme.text_secondary,
            va="bottom",
            ha="right",
            xytext=(-2, 3),
        )
        peak = s.row(int(s["demand"].arg_max() or 0), named=True)
        _label(ax, theme, f"{peak['demand']:,} patients", (peak["date"], peak["demand"]))
        ax.set_ylim(0, _num(s["demand"].max()) * 1.25)
        ax.yaxis.set_major_formatter(FuncFormatter(_thousands))
        ax.set_ylabel("COVID-19 patients in ICU")
        _months(ax)
        _title(
            fig,
            ax,
            theme,
            "California's COVID-19 ICU patients, against normal capacity",
            "Shaded: days surge units are held. Dashed: statewide normal capacity. "
            "Excess is counted per county.",
        )
        return _save(fig, out_dir, "statewide", theme)


def _strain_cmap(theme: Theme) -> LinearSegmentedColormap:
    # the neutral at capacity must stand apart from the surface: near-white on
    # light, mid-gray on dark (the dark band color would vanish into the page)
    middle = theme.reference if theme is DARK else theme.band
    return LinearSegmentedColormap.from_list(
        f"strain-{theme.name}", [theme.blue, middle, theme.orange]
    )


def strain_chart(describe: Results, out_dir: Path, theme: Theme, top: int = 20) -> Path:
    """Primary window: patients / normal capacity per day, for the counties with the
    most unmet patient-days (with no surge units)."""
    by = describe.tables["by_county"].filter(pl.col("window") == "primary")
    names = by.sort("unmet_patient_days", descending=True)["county"].head(top).to_list()
    held = describe.tables["held"].filter(
        (pl.col("window") == "primary") & pl.col("county").is_in(names)
    )
    dates = sorted(set(held["date"]))
    grid = (
        held.pivot(on="date", index="county", values="strain")
        .join(pl.DataFrame({"county": names, "order": range(len(names))}), on="county")
        .sort("order")
    )
    values = grid.select([str(d) for d in dates]).to_numpy().astype(float)
    with _figure(theme, width=8.4, height=5.6) as (fig, ax):
        image = ax.imshow(
            values,
            aspect="auto",
            interpolation="nearest",
            cmap=_strain_cmap(theme),
            norm=TwoSlopeNorm(vmin=0.0, vcenter=1.0, vmax=3.0),
            extent=(
                _datenum(dates[0]),
                _datenum(dates[-1]) + 1,
                len(names) - 0.5,
                -0.5,
            ),
        )
        ax.set_yticks(range(len(names)), grid["county"].to_list(), fontsize=8.5)
        ax.xaxis_date()
        _dates(ax, tuple(range(1, 13)), "%b %Y")
        for side in ("left", "bottom"):
            ax.spines[side].set_visible(False)
        bar = fig.colorbar(image, ax=ax, shrink=0.7, pad=0.02, extend="max")
        bar.set_ticks([0, 1, 2, 3], labels=["0", "1 = at capacity", "2", "3+"])
        bar.outline.set_visible(False)
        bar.ax.tick_params(length=0, labelsize=8.5, colors=theme.text_secondary)
        bar.set_label("ICU patients ÷ normal capacity", color=theme.text_secondary)
        _title(
            fig,
            ax,
            theme,
            "Winter 2020\u201321: where ICUs ran over",
            f"The {top} counties with the most ICU patient-days above normal capacity, "
            "on the days surge units would be held.",
        )
        return _save(fig, out_dir, "strain", theme)


def unmet_chart(describe: Results, out_dir: Path, theme: Theme, top: int = 12) -> Path:
    by = describe.tables["by_county"].filter(pl.col("window") == "primary")
    info = describe.facts["primary"]
    ranked = by.sort("unmet_patient_days", descending=True)
    head = ranked.head(top)
    rest = ranked.tail(max(0, ranked.height - top))
    labels = [*head["county"].to_list(), f"{rest.height} other counties"]
    values = [*head["unmet_patient_days"].to_list(), _num(rest["unmet_patient_days"].sum())]
    with _figure(theme, height=4.8) as (fig, ax):
        ax.grid(axis="x", color=theme.grid, linewidth=0.8)
        y = np.arange(len(labels))[::-1]
        colors = [theme.orange] * head.height + [theme.reference]
        ax.barh(y, values, height=0.62, color=colors)
        for yi, v in zip(y, values, strict=True):
            _label(ax, theme, f"{v:,.0f}", (v, yi), fontsize=8.5)
        ax.set_yticks(y, labels, fontsize=9)
        ax.set_xlim(0, max(*values, 1.0) * 1.15)
        ax.xaxis.set_major_formatter(FuncFormatter(_thousands))
        ax.set_xlabel("ICU patient-days above normal capacity, with no surge units")
        ax.spines["left"].set_visible(False)
        _title(
            fig,
            ax,
            theme,
            f"Winter 2020\u201321: {info['unmet_patient_days_no_units']:,.0f} ICU patient-days "
            "above normal capacity",
            f"K = {info['k_primary']} surge units could absorb at most "
            f"{info['k_absorbable_bound']:,.0f} of them, even moved daily to wherever the "
            "excess was.",
        )
        return _save(fig, out_dir, "unmet", theme)


def capacity_chart(describe: Results, out_dir: Path, theme: Theme) -> Path:
    c = describe.tables["capacity"].filter(
        (pl.col("window") == "primary") & (pl.col("icu_licensed") > 0) & (pl.col("capacity") > 0)
    )
    with _figure(theme, width=6.6, height=5.0) as (fig, ax):
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.grid(color=theme.grid, linewidth=0.8)
        lo, hi = 1.0, _num(c["icu_licensed"].max()) * 1.6
        line = np.array([lo, hi])
        ax.plot(line, line, color=theme.reference, linewidth=1.5, linestyle=(0, (4, 2)))
        ax.plot(line, line / 2, color=theme.reference, linewidth=1, linestyle=(0, (1, 2)))
        _label(ax, theme, "all licensed beds", (hi / 1.9, hi / 1.9), color=theme.text_secondary,
               va="bottom", ha="right", xytext=(0, 4))  # fmt: skip
        _label(ax, theme, "half", (2.5, 1.25), color=theme.text_secondary,
               va="top", ha="left", xytext=(6, -2))  # fmt: skip
        ax.plot(
            c["icu_licensed"], c["capacity"], "o", markersize=8, color=theme.blue,
            markeredgecolor=theme.surface, markeredgewidth=1.5, zorder=3,
        )  # fmt: skip
        for row in c.sort("icu_licensed", descending=True).head(4).iter_rows(named=True):
            _label(ax, theme, row["county"], (row["icu_licensed"], row["capacity"]), fontsize=8.5)
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        fmt = FuncFormatter(lambda x, _: f"{x:,.0f}")
        ax.xaxis.set_major_formatter(fmt)
        ax.yaxis.set_major_formatter(fmt)
        ax.set_xlabel("Licensed adult ICU beds today (HCAI register, 2026)")
        ax.set_ylabel("Normal capacity for COVID patients, autumn 2020")
        median = _num((c["capacity"] / c["icu_licensed"]).median())
        left_out = describe.tables["capacity"].filter(pl.col("window") == "primary").height
        left_out -= c.height
        _title(
            fig,
            ax,
            theme,
            "Autumn 2020 normal capacity: under half the licensed ICU beds",
            f"Median ratio {median:.2f}. Beds from the 2026 register. "
            f"Not shown: {left_out} counties with a zero.",
        )
        return _save(fig, out_dir, "capacity", theme)


MODEL_NAMES = {"persistence": "Persistence", "local_trend": "Local trend", "glm": "Pooled GLM"}
IN_TEXT = {"persistence": "persistence", "local_trend": "the local trend", "glm": "the pooled GLM"}
PERIOD_NAMES = {"development": "Development (summer 2020)", **WINDOW_NAMES}


def scores_chart(fc: Results, out_dir: Path, theme: Theme) -> Path:
    """Each model's CRPS relative to persistence, by period (lead 7)."""
    totals = pl.DataFrame(fc.facts["totals"])
    chosen = fc.facts["chosen"]
    periods = [p for p in PERIOD_NAMES if p in set(totals["period"])]
    base = {
        r["period"]: r["crps"] for r in totals.filter(pl.col("model") == "persistence").to_dicts()
    }
    best = {p: totals.filter(pl.col("period") == p).sort("crps")["model"][0] for p in periods[1:]}
    winners = set(best.values())
    title = f"Development chose {IN_TEXT[chosen]}"
    if len(winners) == 1 and winners != {chosen}:
        title += f"; {IN_TEXT[winners.pop()]} won every test window"
    colors = {"persistence": theme.reference, "local_trend": theme.aqua, "glm": theme.blue}
    every = [
        {r["period"]: r["crps"] for r in totals.filter(pl.col("model") == m).to_dicts()}
        for m in colors
    ]
    with _figure(theme, height=3.6) as (fig, ax):
        ax.grid(axis="x", color=theme.grid, linewidth=0.8)
        y = np.arange(len(periods))[::-1]
        ax.axvline(1, color=theme.reference, linewidth=1.2, linestyle="--")
        # persistence (the reference, always at 1) is drawn last as a ring, so it
        # stays visible when another model lands on top of it
        for m in ("local_trend", "glm", "persistence"):
            color = colors[m]
            rows = {r["period"]: r["crps"] for r in totals.filter(pl.col("model") == m).to_dicts()}
            xs = [rows[p] / base[p] for p in periods]
            if m == "persistence":
                ax.scatter(xs, y, s=110, facecolor="none", edgecolor=color, linewidth=2, zorder=4)
            else:
                ax.scatter(xs, y, s=80, color=color, edgecolor=theme.surface, linewidth=1.5,
                           zorder=3)  # fmt: skip
            # name each model on the row where the three sit furthest apart
            spread = [np.ptp([rows_[p] / base[p] for rows_ in every]) for p in periods]
            row = int(np.argmax(spread))
            below = m == "local_trend"  # alternate so neighbouring names never touch
            _label(ax, theme, MODEL_NAMES[m], (xs[row], y[row]),
                   xytext=(0, -11 if below else 9), ha="center",
                   va="top" if below else "bottom", fontsize=8.5,
                   color=theme.text_secondary)  # fmt: skip
        ax.set_yticks(y, [PERIOD_NAMES[p] for p in periods])
        ax.set_ylim(-0.6, len(periods) - 0.2)
        ax.set_xlabel(
            "CRPS relative to persistence (lower is better; summed over counties and days)"
        )
        ax.set_xlim(0, max(1.6, ax.get_xlim()[1]))
        _title(
            fig,
            ax,
            theme,
            title,
            "Forecasts 8 to 14 days ahead, scored as scenarios on patient counts. "
            "The choice was frozen before any test.",
        )
        return _save(fig, out_dir, "forecast-scores", theme)


def fan_chart(fc: Results, out_dir: Path, theme: Theme) -> Path:
    """Statewide scenarios against what happened, chosen model and the GLM side by side."""
    f = fc.tables["fan"]
    chosen = fc.facts["chosen"]
    shown = [chosen, *[m for m in ("glm", "local_trend", "persistence") if m != chosen][:1]]
    with _figure(theme, width=9.0, height=4.0, ncols=2) as (fig, axes):
        top = _num(f.filter(pl.col("model").is_in(shown))["q95"].max()) * 1.05
        top = max(top, _num(f["actual"].max()) * 1.1)
        for ax, m in zip(axes, shown, strict=True):
            d = f.filter(pl.col("model") == m).sort("date")
            ax.grid(axis="y", color=theme.grid, linewidth=0.8)
            for _, part in d.group_by("decision", maintain_order=True):
                x = part["date"].to_list()
                ax.fill_between(x, part["q05"], part["q95"], color=theme.blue, alpha=0.18, lw=0)
                ax.fill_between(x, part["q25"], part["q75"], color=theme.blue, alpha=0.35, lw=0)
                ax.plot(x, part["q50"], color=theme.blue, linewidth=1.2)
            ax.plot(d["date"], d["actual"], color=theme.text, linewidth=2)
            ax.set_ylim(0, top)
            ax.yaxis.set_major_formatter(FuncFormatter(_thousands))
            _dates(ax, (11, 12, 1, 2, 3), "%b")
            ax.text(0.03, 0.97, MODEL_NAMES[m] + (" (chosen)" if m == chosen else ""),
                    transform=ax.transAxes, va="top", ha="left", fontsize=10,
                    fontweight="bold", color=theme.text)  # fmt: skip
        axes[0].set_ylabel("COVID-19 patients in ICU, statewide")
        axes[1].set_title(" ", pad=34)  # same top margin as the titled panel
        last = f.filter(pl.col("model") == shown[0]).sort("date")
        _label(axes[0], theme, "what happened", (last["date"][-1], last["actual"][-1]),
               xytext=(-6, -8), ha="right", va="top", fontsize=8.5)  # fmt: skip
        _title(
            fig,
            axes[0],
            theme,
            "Winter 2020\u201321: forecasts made 8 to 14 days ahead, week by week",
            "Bands: the middle 50% and 90% of 500 scenarios, summed over counties. "
            "Solid line: reported patients.",
        )
        return _save(fig, out_dir, "forecast-fan", theme)


SHOWN_POLICIES = ("census", "excess", "d_cal", "scenarios", "scenarios_glm", "oracle")
SHORT = {
    "census": "(c) census",
    "excess": "(c\u2032) excess",
    "d_cal": "(d-cal) 2020",
    "scenarios": "(f) scenarios",
    "scenarios_glm": "(f-glm) post hoc",
    "oracle": "(g) oracle",
}


def placements_chart(alloc: Results, out_dir: Path, theme: Theme, top: int = 13) -> Path:
    """Unit-weeks per county over the primary window, for the main policies.
    Every column adds up to K x weeks: the counties shown, the rest, and units not placed."""
    pl_ = alloc.tables["placements"].filter(pl.col("window") == "primary")
    k = alloc.facts["primary"]["k"]
    weeks = pl_["decision"].n_unique()
    shown = pl_.filter(pl.col("policy").is_in(SHOWN_POLICIES))
    totals = shown.group_by("policy", "county").agg(pl.col("units").sum())
    order = (
        totals.group_by("county")
        .agg(pl.col("units").sum())
        .sort(["units", "county"], descending=[True, False])["county"]
        .head(top)
        .to_list()
    )
    idle = shown.group_by("policy", "decision").agg(pl.col("unplaced").first())
    idle_by = dict(idle.group_by("policy").agg(pl.col("unplaced").sum()).iter_rows())
    rows = [*order, "other counties", "not placed"]
    grid = np.zeros((len(rows), len(SHOWN_POLICIES)))
    for j, policy in enumerate(SHOWN_POLICIES):
        got = dict(totals.filter(pl.col("policy") == policy).select("county", "units").iter_rows())
        grid[:top, j] = [got.get(c, 0) for c in order]
        grid[top, j] = sum(v for c, v in got.items() if c not in order)
        grid[top + 1, j] = idle_by[policy]
    if not np.allclose(grid.sum(axis=0), k * weeks):
        raise ValueError("placements do not add up to K x weeks")
    cmap = LinearSegmentedColormap.from_list(f"units-{theme.name}", [theme.surface, theme.blue])
    colored = grid.copy()
    colored[top:] = 0  # the summary rows carry numbers only
    with _figure(theme, width=8.0, height=6.0) as (fig, ax):
        # scale by the largest cell outside (d), whose single county would wash out the rest
        others = [j for j, p in enumerate(SHOWN_POLICIES) if not p.startswith("d_")]
        vmax = float(grid[:top, others].max())
        ax.imshow(np.minimum(colored, vmax), aspect="auto", cmap=cmap, vmin=0, vmax=vmax)
        ax.axhline(top - 0.5, color=theme.baseline, linewidth=1)
        for (i, j), v in np.ndenumerate(grid):
            light = i < top and v > vmax * 0.55
            color = theme.surface if light else theme.text_secondary
            ax.text(j, i, f"{v:,.0f}" if v else "\u00b7", ha="center", va="center",
                    fontsize=8, color=color)  # fmt: skip
        ax.set_xticks(range(len(SHOWN_POLICIES)), [SHORT[p] for p in SHOWN_POLICIES], fontsize=8.5)
        ax.set_yticks(range(len(rows)), rows)
        for label in ax.get_yticklabels()[top:]:
            label.set_style("italic")
        for side in ("left", "bottom", "top"):
            ax.spines[side].set_visible(False)
        _title(
            fig,
            ax,
            theme,
            f"Winter 2020\u201321: where each policy put its {k} units",
            f"Unit-weeks over {weeks} weekly decisions; each column adds up to "
            f"{k * weeks:,}. The oracle saw the future.",
        )
        return _save(fig, out_dir, "placements", theme)


# --- the backtest ---------------------------------------------------------------------

OUTCOME_POLICIES = (
    "none", "population", "cases", "census", "excess", "d_lit", "d_cal",
    "point", "scenarios", "scenarios_glm", "oracle",
)  # fmt: skip
OUTCOME_SHORT = {
    "none": "no surge units",
    "population": "(a) population",
    "cases": "(b) cases",
    "census": "(c) ICU census",
    "excess": "(c\u2032) current excess",
    "d_lit": "(d-lit) 2020, 0.15",
    "d_cal": "(d-cal) 2020, calibrated",
    "point": "(e) point forecast",
    "scenarios": "(f) scenarios",
    "scenarios_glm": "(f-glm) GLM, post hoc",
    "oracle": "(g) oracle",
}


def outcomes_chart(bt: Results, out_dir: Path, theme: Theme) -> Path:
    """Total unmet ICU patient-days by policy, one panel per test window."""
    names = [w for w in WINDOW_NAMES if w in bt.facts["primary"]]
    h = bt.facts["primary"]["primary"]
    with _figure(theme, width=11.0, height=4.8, ncols=len(names)) as (fig, axes):
        y = np.arange(len(OUTCOME_POLICIES))[::-1]
        for ax, w in zip(axes, names, strict=True):
            f = bt.facts["primary"][w]
            t = f["totals"]
            vals = [t[p] for p in OUTCOME_POLICIES]
            colors = []
            for p in OUTCOME_POLICIES:
                if p == "scenarios":
                    colors.append(theme.blue)
                elif p == f["best_simple"]:
                    colors.append(theme.orange)
                else:
                    colors.append(theme.reference)
            ax.grid(axis="x", color=theme.grid, linewidth=0.8)
            bars = ax.barh(y, vals, color=colors, height=0.68, edgecolor=theme.surface,
                           linewidth=2)  # fmt: skip
            post = OUTCOME_POLICIES.index("scenarios_glm")
            bars[post].set_facecolor(theme.surface)
            bars[post].set_edgecolor(theme.blue)
            bars[post].set_hatch("////")
            for yi, v in zip(y, vals, strict=True):
                _label(ax, theme, f"{v:,.0f}", (v, yi), fontsize=8, color=theme.text_secondary,
                       xytext=(3, 0))  # fmt: skip
            ax.set_xlim(0, max(*vals, 1.0) * 1.28)
            ax.xaxis.set_major_formatter(FuncFormatter(_thousands))
            ax.tick_params(axis="x", labelsize=8)
            ax.set_yticks(y, [OUTCOME_SHORT[p] for p in OUTCOME_POLICIES] if ax is axes[0]
                          else [""] * len(y))  # fmt: skip
            ax.set_xlabel(f"{WINDOW_NAMES[w]}, K = {f['k']}", fontsize=9)
        axes[0].set_title(" ", pad=34)
        for ax in axes[1:]:
            ax.set_title(" ", pad=34)
        _title(
            fig,
            axes[0],
            theme,
            f"Winter 2020\u201321: (f) minus the best simple rule = {h['estimate']:+,.0f} "
            f"patient-days (95% interval {h['lo']:+,.0f} to {h['hi']:+,.0f})",
            "Unmet ICU patient-days. Blue: (f); orange: best simple rule; hatched: post hoc."
            + (
                " (d-lit) = (d-cal): all units to the largest projected shortfall."
                if all(bt.facts["primary"][w]["d_lit_equals_d_cal"] for w in names)
                else ""
            ),
        )
        return _save(fig, out_dir, "outcomes", theme)


def h1_chart(bt: Results, out_dir: Path, theme: Theme) -> Path:
    """Week by week in the primary window: (f) minus the best simple rule."""
    h = bt.facts["primary"]["primary"]
    best = h["best_simple"]
    out = bt.tables["outcomes"].filter(
        (pl.col("run") == "primary") & (pl.col("window") == "primary")
    )
    wide = (
        out.filter(pl.col("policy").is_in(["scenarios", best]))
        .pivot(on="policy", index="decision", values="unmet")
        .sort("decision")
    )
    d = (wide["scenarios"] - wide[best]).to_numpy()
    days = [_datenum(x) for x in wide["decision"].to_list()]
    verdict = "H1 holds" if h["interval_below_zero"] else "H1 is not supported"
    with _figure(theme, height=3.9) as (fig, ax):
        ax.grid(axis="y", color=theme.grid, linewidth=0.8)
        colors = [theme.blue if v < 0 else theme.orange for v in d]
        ax.bar(days, d, width=5.0, color=colors, edgecolor=theme.surface, linewidth=2)
        ax.axhline(0, color=theme.baseline, linewidth=1)
        ax.xaxis_date()
        _dates(ax, (11, 12, 1, 2), "%b %Y")
        ax.yaxis.set_major_formatter(FuncFormatter(_thousands))
        ax.set_ylabel(f"(f) minus {OUTCOME_SHORT[best]}, patient-days")
        _title(
            fig,
            ax,
            theme,
            f"{verdict}: (f) minus the best simple rule = {h['estimate']:+,.0f} "
            f"(95% interval {h['lo']:+,.0f} to {h['hi']:+,.0f})",
            f"Of {h['weeks']} weekly decisions, (f) was lower in {h['weeks_scenarios_lower']} "
            f"(blue), tied in {h['weeks_tied']}, higher in {h['weeks_scenarios_higher']} "
            f"(orange). Sign-flip p = {h['sign_flip_p_one_sided']:.3f}, one-sided.",
        )
        return _save(fig, out_dir, "h1-weekly", theme)


def sensitivity_chart(bt: Results, out_dir: Path, theme: Theme) -> Path:
    """(f) minus the best simple rule in every run, as a share of the best rule's total."""
    runs = bt.tables["settings"]["run"].unique(maintain_order=True).to_list()  # primary first
    names = [w for w in WINDOW_NAMES if w in bt.facts["primary"]]
    with _figure(theme, width=11.0, height=4.6, ncols=len(names)) as (fig, axes):
        y = np.arange(len(runs))[::-1]
        for ax, w in zip(axes, names, strict=True):
            ax.grid(axis="x", color=theme.grid, linewidth=0.8)
            ax.axvline(0, color=theme.baseline, linewidth=1)
            ax.axhline(y[0] - 0.5, color=theme.grid, linewidth=1)  # the primary run, then the rest
            for yi, r in zip(y, runs, strict=True):
                f = bt.facts[r][w]
                base = f["totals"][f["best_simple"]]
                if base <= 0:
                    continue
                est, lo, hi = (100 * f[k] / base for k in ("estimate", "lo", "hi"))
                color = theme.blue if f["hi"] < 0 else theme.reference
                ax.plot([lo, hi], [yi, yi], color=color, linewidth=2, solid_capstyle="round")
                ax.scatter([est], [yi], s=64 if r == "primary" else 44, color=color,
                           edgecolor=theme.surface, linewidth=1.5, zorder=3)  # fmt: skip
            ax.set_yticks(y, runs if ax is axes[0] else [""] * len(y))
            ax.set_xlabel(f"{WINDOW_NAMES[w]}: % of the best simple rule", fontsize=9)
            ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: minus(f"{v:.0f}%")))
            ax.set_title(" ", pad=34)
        _title(
            fig,
            axes[0],
            theme,
            "(f) minus the best simple rule, in every sensitivity run",
            "Dot: estimate; line: 95% block-bootstrap interval; blue where it is all below 0. "
            "Each run changes one setting; \u03bb runs compare unweighted totals.",
        )
        return _save(fig, out_dir, "sensitivity", theme)


Chart = Callable[[Results, Path, Theme], Path]

CHARTS: dict[str, tuple[Chart, ...]] = {
    "describe": (statewide_chart, strain_chart, unmet_chart, capacity_chart),
    "forecast": (scores_chart, fan_chart),
    "allocate": (placements_chart,),
    "backtest": (outcomes_chart, h1_chart, sensitivity_chart),
}


def draw_all(results: dict[str, Results], out_dir: Path) -> list[Path]:
    """Every chart in both themes."""
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for stage, charts in CHARTS.items():
        for chart in charts:
            for theme in THEMES:
                paths.append(chart(results[stage], out_dir, theme))
    return paths
