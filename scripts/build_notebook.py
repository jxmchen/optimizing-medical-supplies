"""Write notebooks/medsupply_report.ipynb from the cells below (unexecuted).

    uv run python scripts/build_notebook.py && uv run python scripts/run_notebook.py

The notebook is the working behind the README. It calls the same functions as
`medsupply report`, so the two can't disagree, and every number in its text is
computed from the saved results.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

NOTEBOOK = Path(__file__).resolve().parent.parent / "notebooks" / "medsupply_report.ipynb"

CELLS: list[tuple[str, str]] = [
    (
        "md",
        """# Surge ICU capacity for California counties: the full report

This notebook is the working behind the [README](../README.md). It reads the results saved by `uv run medsupply all` and calls the same functions as `uv run medsupply report`, so its tables match [docs/results.md](../docs/results.md) exactly. Every result in the text is computed from the saved results; only settings, such as the 500 scenarios, are written in.

The question, the policies and the test were fixed in [the analysis plan](../docs/analysis_plan.md) before any result existed. Its *Deviations* section lists every later change, each dated and stamped with what was known at the time.

By default the notebook loads saved results (`RECOMPUTE = False`). Set it to `True` to rebuild everything from the raw data first (about a minute, after `uv run medsupply download`).""",
    ),
    (
        "code",
        """import tempfile
from datetime import timedelta
from pathlib import Path

import polars as pl
from IPython.display import Image, Markdown, display

from medsupply import allocate, cli, config, store
from medsupply.data import download
from medsupply.report import figures, results

RECOMPUTE = False  # True re-runs every stage from data/raw/ first

if RECOMPUTE:
    assert cli.main(["all", "--out", tempfile.mkdtemp()]) == 0

cfg = config.load()
STAGES = ["data", "describe", "forecast", "allocate", "backtest"]
R = {s: store.load(s, cfg, inputs=download.checksums()) for s in STAGES}  # refuses stale results

figures.DPI = 100  # smaller images keep the notebook light
FIG = Path(tempfile.mkdtemp())


def show(chart, stage: str) -> None:
    display(Image(filename=str(chart(R[stage], FIG, figures.LIGHT)), width=780))


def note(text: str) -> None:
    display(Markdown(text))


def section(text: str) -> None:
    \"\"\"A results.md section without its heading (the notebook has its own).\"\"\"
    note("\\n".join(line for line in text.splitlines() if not line.startswith("## ")))


pl.Config.set_tbl_rows(30)
pl.Config.set_tbl_hide_dataframe_shape(True)
print(f"loaded {', '.join(STAGES)}; every stage built from the same raw files and code")""",
    ),
    ("md", "## 1. The answer"),
    ("code", 'section(results.headline(R["backtest"]))'),
    (
        "md",
        """## 2. The question, and what changed since 2020

The 2020 entry to the MSBA COVID-19 Analytics Challenge asked where California should send ventilators to minimize deaths. It projected cases with a log-linear fit per county, turned them into ventilator need with a 15% constant from Michigan, and fit a death regression per county on a few weeks of data. The allocation itself was not in the repository. The original notebooks and write-up are unchanged in [`original-2020/`](../original-2020/).

The rebuild keeps the question's shape: a fixed stock, placed ahead of time, under uncertainty. It changes three things on purpose:

- **ICU beds, not ventilators.** County ventilator counts were never published; ICU census and capacity were, every day.
- **Unmet ICU demand, not deaths.** County data can't separate the effect of a shortage on deaths from how sick a place was. Deaths appear only as a labelled illustration (section 9).
- **A backtest.** Every policy decides with only the data it would have had, a week ahead, and is scored on what then happened in three waves.""",
    ),
    ("md", "## 3. Data and the size of the problem"),
    (
        "code",
        """checks = R["data"].tables["checks"]
daily = R["data"].tables["daily"]
note(
    f"**Data:** {daily['county'].n_unique()} counties with hospital data, "
    f"{daily.height:,} county-days from {daily['date'].min()} to {daily['date'].max()}. "
    f"{int(checks['ok'].sum())} of {checks.height} data checks passed; "
    "every fatal check must pass before any stage runs."
)
checks.select("check", "ok", "fatal", "detail")""",
    ),
    (
        "code",
        'section(results.scale_section(R["describe"], cfg))\nshow(figures.statewide_chart, "describe")',
    ),
    (
        "md",
        "Normal capacity moves between windows: it is measured on the non-COVID census just before each wave, and licensed beds are a present-day snapshot. The chart puts the two side by side.",
    ),
    ("code", 'show(figures.capacity_chart, "describe")'),
    ("md", "## 4. Forecasts"),
    (
        "code",
        'section(results.forecast_section(R["forecast"]))\nshow(figures.scores_chart, "forecast")',
    ),
    (
        "md",
        "The fan chart shows why persistence won the summer and lost the winter. It can't see a wave turn: its scenarios sit below what happened while ICU demand climbed through December, and above it as demand fell in February. The GLM follows both turns more closely, though it overshoots near the peak.",
    ),
    ("code", 'show(figures.fan_chart, "forecast")'),
    ("md", "## 5. Where each policy put its units, and what that left unmet"),
    (
        "code",
        'show(figures.placements_chart, "allocate")\nsection(results.outcomes_section(R["backtest"], R["allocate"], cfg))',
    ),
    ("code", 'show(figures.outcomes_chart, "backtest")'),
    (
        "md",
        """### The week that mattered most

The cell finds the week with the largest gap between (f) and the best simple rule and compares the two placements county by county, with the oracle for reference.""",
    ),
    (
        "code",
        """bt = R["backtest"]
best = bt.facts["primary"]["primary"]["best_simple"]
out = bt.tables["outcomes"].filter((pl.col("run") == "primary") & (pl.col("window") == "primary"))
weekly = out.pivot(on="policy", index="decision", values="unmet").with_columns(
    (pl.col("scenarios") - pl.col(best)).alias("gap")
)
week = weekly.sort("gap")["decision"][0]
policies = [best, "scenarios", "oracle"]

placed = R["allocate"].tables["placements"].filter(
    (pl.col("window") == "primary")
    & (pl.col("decision") == week)
    & pl.col("policy").is_in(policies)
)
units = placed.pivot(on="policy", index="county", values="units")
first = week + timedelta(days=cfg.allocate.lead_days)
last = first + timedelta(days=cfg.allocate.hold_days - 1)
held = daily.filter(pl.col("date").is_between(first, last))
cap = R["describe"].tables["capacity"].filter(pl.col("window") == "primary")
cap = cap.select("county", "capacity")
per = held.join(cap, on="county").join(units, on="county")
short = {p: allocate.LABELS[p][:4].strip() for p in policies}  # "(c\\u2032)", "(f)", "(g)"
over = pl.col("demand") - pl.col("capacity")
unmet = per.group_by("county").agg(
    pl.col("demand").max().alias("peak patients"),
    pl.col("capacity").first(),
    *(pl.col(p).first().alias(f"units {short[p]}") for p in policies),
    *((over - pl.col(p)).clip(lower_bound=0).sum().alias(f"unmet {short[p]}") for p in policies),
)
b = short[best]
gap = (pl.col("unmet (f)") - pl.col(f"unmet {b}")).alias("(f) \\u2212 best")
diff = unmet.with_columns(gap).filter(
    (pl.col("(f) \\u2212 best") != 0) | (pl.col(f"units {b}") != pl.col("units (f)"))
)
top = diff.sort("(f) \\u2212 best").head(3).to_dicts()
total = diff["(f) \\u2212 best"].sum()
note(
    f"Decision of **{week}** (units held {first} to {last}): "
    f"(f) left {abs(total):,.0f} {'fewer' if total < 0 else 'more'} unmet patient-days than "
    f"{allocate.LABELS[best]}. Where (f) gained most: "
    + "; ".join(
        f"{r['county']} (normal capacity {r['capacity']:g}, peak {r['peak patients']} patients): "
        f"units {b} {r[f'units {b}']}, (f) {r['units (f)']}, oracle {r['units (g)']}"
        for r in top
    )
    + ". Only counties whose units or unmet demand differ between the two are listed."
)
with pl.Config(tbl_cols=-1, tbl_width_chars=200):
    display(diff.sort("(f) \\u2212 best"))""",
    ),
    (
        "md",
        "(c\\u2032) follows *today's* excess, so a county that is just reaching capacity gets few units. (f) weighs where the excess could be in 8 to 14 days across 500 scenarios, so it can send units ahead of a rise. The table above shows whether that is what happened in this week.",
    ),
    ("md", "## 6. The test, and the other comparisons"),
    (
        "code",
        'section(results.comparisons_section(R["backtest"], cfg))\nshow(figures.h1_chart, "backtest")',
    ),
    ("code", 'note(results.weekly_section(R["backtest"]))'),
    ("md", "## 7. Sensitivity"),
    (
        "code",
        'section(results.sensitivity_section(R["backtest"]))\nshow(figures.sensitivity_chart, "backtest")',
    ),
    ("md", "## 8. Equity weights"),
    ("code", 'section(results.equity_section(R["backtest"]))'),
    ("md", "## 9. Deaths: an illustration, not an estimate"),
    (
        "code",
        'section(results.deaths_section(R["backtest"]))\nnote("\\n".join(f"{i}. {r}" for i, r in enumerate(results.REFERENCES, 1)))',
    ),
    ("md", "## 10. What these results do not show"),
    (
        "code",
        "section(results.limits_section().replace('](analysis_plan.md)', '](../docs/analysis_plan.md)'))",
    ),
    (
        "md",
        """## Reproduce

```bash
uv sync
uv run medsupply download   # public data into data/raw/, checksums verified
uv run medsupply all        # every stage, then docs/results.md and docs/figures/
uv run python scripts/run_notebook.py
```

Every stage saves its results with a fingerprint of the settings, the source code and the library versions, and refuses to load results made from other inputs.""",
    ),
]


def build() -> nbformat.NotebookNode:
    nb = new_notebook()  # type: ignore[no-untyped-call]
    for kind, source in CELLS:
        cell = new_markdown_cell(source) if kind == "md" else new_code_cell(source)  # type: ignore[no-untyped-call]
        nb.cells.append(cell)
    nb.metadata["kernelspec"] = {
        "display_name": "Python 3",
        "language": "python",
        "name": "python3",
    }
    nb.metadata["language_info"] = {"name": "python"}
    return nb


if __name__ == "__main__":
    NOTEBOOK.parent.mkdir(exist_ok=True)
    nbformat.write(build(), NOTEBOOK)  # type: ignore[no-untyped-call]
    # the cells follow the project's formatting, so CI's format check passes
    subprocess.run([sys.executable, "-m", "ruff", "format", "-q", str(NOTEBOOK)], check=True)  # noqa: S603
    print(f"wrote {NOTEBOOK.name} ({len(CELLS)} cells, not executed)")
