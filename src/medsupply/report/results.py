"""docs/results.md, written from the saved results of every stage.

Every number the README and the notebook quote is in this file, and every one
of them is computed here from the saved results, never typed in.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import polars as pl

from .. import allocate, backtest
from ..config import Config
from ..store import Results
from .figures import MODEL_NAMES, PERIOD_NAMES, WINDOW_NAMES

Cell = Callable[[Any], str]


def table(header: Sequence[str], rows: Sequence[Sequence[Any]], align: str = "") -> str:
    """A GitHub markdown table. `align` gives one letter per column: l or r (default r,
    except the first column)."""
    align = align or "l" + "r" * (len(header) - 1)
    rule = ["---:" if a == "r" else ":---" for a in align]
    lines = ["| " + " | ".join(header) + " |", "| " + " | ".join(rule) + " |"]
    lines += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return "\n".join(lines)


def n(v: float, signed: bool = False) -> str:
    """A count of patient-days: thousands separators, typographic minus."""
    text = f"{v:+,.0f}" if signed and round(v) != 0 else f"{abs(v) if round(v) == 0 else v:,.0f}"
    return text.replace("-", "\u2212")


def iv(f: dict[str, Any]) -> str:
    return f"{n(f['estimate'], True)} [{n(f['lo'], True)}, {n(f['hi'], True)}]"


def pct(v: float | None, digits: int = 0) -> str:
    return "n/a" if v is None else f"{v:.{digits}%}".replace("-", "\u2212")


# ---------------------------------------------------------------- deaths (section 8)


@dataclass(frozen=True)
class DeathRates:
    """Excess deaths per unmet ICU patient-day: mortality x (ratio - 1) / length of stay.

    Every input is a published figure; nothing is estimated here (analysis plan, section 8).
    """

    icu_mortality: float = 0.355  # Armstrong, Kane & Cook (2021), studies to 30 Sep 2020
    ratio_low: float = 1.11  # Kadri et al. (2021): surge index 50th-75th percentile, adj. OR
    ratio_high: float = 2.00  # Kadri et al. (2021): above the 99th percentile, adj. OR
    icu_days: float = 7.0  # Rees et al. (2020): median ICU stay outside China

    @property
    def low(self) -> float:
        return self.icu_mortality * (self.ratio_low - 1) / self.icu_days

    @property
    def high(self) -> float:
        return self.icu_mortality * (self.ratio_high - 1) / self.icu_days


RATES = DeathRates()

REFERENCES = (
    "Armstrong RA, Kane AD, Kursumovic E, Oglesby FC, Cook TM. Mortality in patients "
    "admitted to intensive care with COVID-19: an updated systematic review and "
    "meta-analysis of observational studies. *Anaesthesia* 2021;76:537\u2013548.",
    "Bravata DM, Perkins AJ, Myers LJ, et al. Association of intensive care unit patient "
    "load and demand with mortality rates in US Department of Veterans Affairs hospitals "
    "during the COVID-19 pandemic. *JAMA Netw Open* 2021;4(1):e2034266.",
    "Kadri SS, Sun J, Lawandi A, et al. Association between caseload surge and COVID-19 "
    "survival in 558 U.S. hospitals, March to August 2020. *Ann Intern Med* "
    "2021;174(9):1240\u20131251.",
    "Rees EM, Nightingale ES, Jafari Y, et al. COVID-19 length of hospital stay: a "
    "systematic review and data synthesis. *BMC Med* 2020;18:270.",
)


# ---------------------------------------------------------------- sections


def _windows(bt: Results) -> list[str]:
    return [w for w in WINDOW_NAMES if w in bt.facts["primary"]]


def headline(bt: Results) -> str:
    h = bt.facts["primary"]["primary"]
    t = h["totals"]
    best = allocate.LABELS[h["best_simple"]]
    verdict = "**H1 holds.**" if h["interval_below_zero"] else "**H1 is not supported.**"
    base = t[h["best_simple"]]
    share = -h["estimate"] / base if base > 0 else None
    return "\n".join(
        [
            "## 1. The answer",
            "",
            f"{verdict} In the winter 2020\u201321 wave, with K = {h['k']} surge ICU units, the "
            f"scenario optimizer (f) left {n(t['scenarios'])} unmet ICU patient-days; the best "
            f"simple rule, {best}, left {n(t[h['best_simple']])}. The difference is "
            f"{n(h['estimate'], True)} patient-days"
            + ("" if share is None else f" ({pct(share, 1)} of the best rule's total)")
            + f", with a 95% block-bootstrap interval of {n(h['lo'], True)} to {n(h['hi'], True)}. "
            "The plan's test was that the whole interval lies below 0.",
            "",
            f"- Of {h['weeks']} weekly decisions, (f) was lower in {h['weeks_scenarios_lower']}, "
            f"tied in {h['weeks_tied']} and higher in {h['weeks_scenarios_higher']}. The exact "
            f"sign-flip test gives p = {h['sign_flip_p_one_sided']:.3f} (one-sided) and "
            f"{h['sign_flip_p_two_sided']:.3f} (two-sided).",
            f"- With no surge units, the window had {n(t['none'])} unmet patient-days. The "
            f"oracle, which knew the future, left {n(t['oracle'])}. (f) closed "
            f"{pct(h['gap_closed'])} of the gap between the best simple rule and the oracle.",
            *(
                [
                    "- The gain is real but small: a rule that simply follows today's excess "
                    "demand already captures most of what K units can do."
                ]
                if h["interval_below_zero"] and share is not None and share < 0.05
                else []
            ),
        ]
    )


def scale_section(desc: Results, cfg: Config) -> str:
    rows = []
    for w, f in desc.facts.items():
        rows.append(
            [
                WINDOW_NAMES[w],
                f"{f['held_start']} to {f['held_end']}",
                f["decisions"],
                n(f["normal_capacity"]),
                f["k_primary"],
                f["counties_over_capacity"],
                n(f["peak_daily_excess"]),
                n(f["unmet_patient_days_no_units"]),
                n(f["k_absorbable_bound"]),
            ]
        )
    return "\n".join(
        [
            "## 2. The size of the problem",
            "",
            "Normal capacity C is each county's median of COVID ICU patients plus available ICU "
            f"beds over the {cfg.capacity.baseline_days} days before a window. K is "
            f"{cfg.allocate.primary_k_share:.0%} of the statewide total. The last "
            "column is the most K units could absorb even if they could move daily to wherever "
            "the excess was, within each county's cap: no weekly policy can beat it.",
            "",
            table(
                [
                    "Window",
                    "Days units are held",
                    "Decisions",
                    "Normal capacity",
                    "K",
                    "Counties over capacity",
                    "Peak daily excess",
                    "Unmet patient-days, no units",
                    "Most K could absorb",
                ],
                rows,
            ),
        ]
    )


def forecast_section(fc: Results) -> str:
    totals = pl.DataFrame(fc.facts["totals"])
    rows = []
    for period in PERIOD_NAMES:
        part = totals.filter(pl.col("period") == period).sort("crps")
        for r in part.iter_rows(named=True):
            rows.append(
                [
                    PERIOD_NAMES[period],
                    MODEL_NAMES[r["model"]],
                    n(r["crps"]),
                    f"{r['cover50']:.2f}",
                    f"{r['cover90']:.2f}",
                    f"{r['cover90_patients']:.2f}",
                ]
            )
    tests = [p for p in PERIOD_NAMES if p != "development"]
    best = {
        p: totals.filter(pl.col("period") == p).sort("crps")["model"][0]
        for p in tests
        if p in set(totals["period"])
    }
    winners = set(best.values())
    if winners == {"glm"} and fc.facts["chosen"] != "glm":
        best_line = (
            "In every test window the pooled GLM scored best; it is used only in the post-hoc "
            "policy (f-glm). "
        )
    else:
        best_line = (
            "Lowest CRPS by test window: "
            + "; ".join(f"{WINDOW_NAMES[p]} {MODEL_NAMES[m]}" for p, m in best.items())
            + ". "
        )
    sens = fc.facts["development_common_pool"]
    lead = fc.facts["lead_7"]
    return "\n".join(
        [
            "## 3. Forecasts",
            "",
            f"Development chose **{MODEL_NAMES[fc.facts['chosen']].lower()}** on total CRPS "
            "at lead 7 (lower is better), and the choice was frozen before any test. "
            + best_line
            + "Coverage is the share of county-days inside the scenarios' central 50% "
            "and 90%; the last column weights the 90% coverage by patients.",
            "",
            table(["Period", "Model", "CRPS", "50%", "90%", "90%, by patients"], rows),
            "",
            f"- On the {sens['dates']} development dates where every model had at least 35 past "
            f"origins, the lowest CRPS is {MODEL_NAMES[sens['would_choose']].lower()}. This was "
            "computed after scoring and not used.",
            "- Error pools at lead 7 (first development date / first primary date): "
            + "; ".join(f"{MODEL_NAMES[m]} {v[0]} / {v[1]}" for m, v in lead["pool"].items())
            + f". The GLM's forecasts hit the cap {lead['capped_forecasts']['glm']} times; "
            f"{lead['unconverged_glm_fits']} GLM fits failed to converge.",
        ]
    )


POLICY_ORDER = (
    backtest.NONE,
    *allocate.SIMPLE,
    "d_lit",
    "d_cal",
    "point",
    backtest.FILLED,
    "scenarios",
    "scenarios_glm",
    "oracle",
)


def outcomes_section(bt: Results, alloc: Results, cfg: Config) -> str:
    ws = _windows(bt)
    rows = []
    for p in POLICY_ORDER:
        row = [backtest.LABELS[p]]
        for w in ws:
            row.append(n(bt.facts["primary"][w]["totals"][p]))
        for w in ws:
            used = alloc.facts[w]["counties_used"].get(p)
            idle = alloc.facts[w]["unplaced"].get(p)
            row.append("" if used is None else f"{used:.1f} / {n(idle)}")
        rows.append(row)
    names = [WINDOW_NAMES[w] for w in ws]
    same = all(bt.facts["primary"][w]["d_lit_equals_d_cal"] for w in ws)
    notes = [
        "- *Counties / idle* is the mean number of counties given units each week, and the "
        "unit-weeks left unplaced. A unit is left unplaced when it gains nothing against the "
        "policy's own forecast, which is not the same as being useless in reality. A policy "
        "that plans on a single forecast leaves more units idle than one that plans on many "
        "scenarios.",
        "- *(e) with its idle units placed by census* is a decomposition device, not a policy "
        "(deviation 5).",
    ]
    placed = alloc.tables["placements"].filter(
        (pl.col("policy") == "d_cal") & (pl.col("units") > 0)
    )
    where = sorted(set(placed["county"].to_list()))
    if same:
        to = f"to {where[0]} every week" if len(where) == 1 else f"to {len(where)} counties"
        notes.append(
            "- (d-lit) and (d-cal) placed every unit identically. Both 2020 projections exceed "
            "every county's cap, so every unit has the same gain and the tie rule (largest "
            f"projected shortfall) sends all of them {to}, in every window. The 2020 share "
            "constant doesn't matter once the growth curve is saturated."
        )
    return "\n".join(
        [
            "## 4. Unmet ICU patient-days by policy",
            "",
            f"Primary setting (K = {cfg.allocate.primary_k_share:.0%} of normal capacity, lead "
            f"{cfg.allocate.lead_days}, no equity weights). Lower is "
            "better.",
            "",
            table(
                ["Policy", *names, *(f"{x}: counties / idle" for x in names)],
                rows,
            ),
            "",
            *notes,
        ]
    )


COMPARISONS = {
    "scenarios - best simple": "(f) \u2212 best simple rule (H1 in the primary window)",
    "scenarios - point": "(f) \u2212 (e), point forecast",
    "scenarios - point_filled": "(f) \u2212 (e) with its idle units placed",
    "point_filled - point": "of which: (e)'s idle units",
    "scenarios - d_cal": "(f) \u2212 (d-cal), the 2020 method",
    "scenarios - oracle": "(f) \u2212 oracle",
    "scenarios_glm - best simple": "(f-glm) \u2212 best simple rule (post hoc)",
    "scenarios_glm - scenarios": "(f-glm) \u2212 (f) (post hoc)",
}


def comparisons_section(bt: Results, cfg: Config) -> str:
    c = bt.tables["comparisons"].filter(pl.col("run") == "primary")
    ws = _windows(bt)
    rows = []
    for key, label in COMPARISONS.items():
        row = [label]
        for w in ws:
            r = c.filter((pl.col("window") == w) & (pl.col("comparison") == key)).row(0, named=True)
            row.append(iv(r))
        rows.append(row)
    gap = ["Share of the gap to the oracle closed by (f)"] + [
        pct(bt.facts["primary"][w]["gap_closed"]) for w in ws
    ]
    gap_glm = ["... by (f-glm), post hoc"] + [
        pct(bt.facts["primary"][w]["gap_closed_glm"]) for w in ws
    ]
    idle = ["Share of (e)'s gap to (f) from its idle units"] + [
        pct(bt.facts["primary"][w]["idle_share_of_point_gap"]) for w in ws
    ]
    h = {w: bt.facts["primary"][w] for w in ws}
    secondary = [
        f"{WINDOW_NAMES[w]}: {iv(h[w])}, interval "
        + ("below 0" if h[w]["interval_below_zero"] else "includes 0")
        for w in ws[1:]
    ]
    return "\n".join(
        [
            "## 5. Comparisons",
            "",
            "Total patient-days over the window, with the 95% moving-block bootstrap interval "
            f"(blocks of {cfg.backtest.block_weeks} weeks, {cfg.backtest.bootstrap} resamples; "
            "the best simple rule is chosen again in every "
            "resample). Negative means the first policy left fewer unmet patient-days. Only the "
            "first row in the primary window carries a verdict.",
            "",
            table(["Comparison", *(WINDOW_NAMES[w] for w in ws)], [*rows, gap, gap_glm, idle]),
            "",
            "- Secondary windows, (f) \u2212 best simple rule (no verdict): "
            + "; ".join(secondary)
            + ".",
            f"- In the primary window, {pct(h['primary']['idle_share_of_point_gap'])} of (f)'s "
            "lead over (e) comes from the units (e) leaves idle when its single median forecast "
            "puts counties under capacity; the rest comes from where (f) puts the units it "
            "places.",
        ]
    )


def weekly_section(bt: Results) -> str:
    h = bt.facts["primary"]["primary"]
    best = h["best_simple"]
    out = bt.tables["outcomes"].filter(
        (pl.col("run") == "primary") & (pl.col("window") == "primary")
    )
    wide = (
        out.filter(pl.col("policy").is_in(["scenarios", best, "oracle", backtest.NONE]))
        .pivot(on="policy", index="decision", values="unmet")
        .sort("decision")
    )
    rows = [
        [
            r["decision"].isoformat(),
            n(r[backtest.NONE]),
            n(r[best]),
            n(r["scenarios"]),
            n(r["scenarios"] - r[best], True),
            n(r["oracle"]),
        ]
        for r in wide.iter_rows(named=True)
    ]
    return "\n".join(
        [
            "### Week by week, primary window",
            "",
            table(
                [
                    "Decision",
                    "No units",
                    allocate.LABELS[best],
                    "(f)",
                    "(f) \u2212 best",
                    "Oracle",
                ],
                rows,
            ),
        ]
    )


def sensitivity_section(bt: Results) -> str:
    ws = _windows(bt)
    runs = bt.tables["settings"]["run"].unique(maintain_order=True).to_list()
    rows = []
    for r in runs:
        row = [r]
        for w in ws:
            f = bt.facts[r][w]
            mark = "" if f["interval_below_zero"] else " \u2020"
            row.append(f"{iv(f)}{mark}")
        row.append(pct(bt.facts[r]["primary"]["gap_closed"]))
        rows.append(row)
    return "\n".join(
        [
            "## 6. Sensitivity",
            "",
            "Each run changes one setting from the primary run (deviation 5) and reports (f) "
            "\u2212 the best simple rule, with its 95% interval; \u2020 marks an interval that "
            "includes 0. The \u03bb runs compare unweighted totals. Best simple rule across "
            "runs and windows: "
            + ", ".join(
                sorted({allocate.LABELS[bt.facts[r][w]["best_simple"]] for r in runs for w in ws})
            )
            + ".",
            "",
            table(
                ["Run", *(WINDOW_NAMES[w] for w in ws), "Gap closed, primary"],
                rows,
            ),
        ]
    )


def equity_section(bt: Results) -> str:
    out = bt.tables["outcomes"].filter(pl.col("window") == "primary")
    runs = [
        r
        for r in bt.tables["settings"]["run"].unique(maintain_order=True).to_list()
        if r == "primary" or r.startswith("lambda")
    ]
    rows = []
    for r in runs:
        part = out.filter(pl.col("run") == r)
        t = part.group_by("policy").agg(pl.col("unmet").sum(), pl.col("unmet_high_svi").sum())
        got = {p: (u, h) for p, u, h in t.iter_rows()}
        rows.append(
            [
                "\u03bb = 0 (primary)" if r == "primary" else r.replace("lambda", "\u03bb ="),
                n(got["scenarios"][0]),
                n(got["scenarios"][1]),
                n(got["excess"][0]),
                n(got["excess"][1]),
            ]
        )
    return "\n".join(
        [
            "## 7. Equity weights, primary window",
            "",
            "Weights `1 + \u03bb \u00d7 SVI` make the optimizer count unmet demand in socially "
            "vulnerable counties more. The proportional rules use no weights, so (c\u2032) is the "
            "same in every row. *High-SVI* means counties above the median SVI percentile.",
            "",
            table(
                [
                    "Weights",
                    "(f) total",
                    "(f) high-SVI counties",
                    "(c\u2032) total",
                    "(c\u2032) high-SVI counties",
                ],
                rows,
            ),
        ]
    )


def deaths_section(bt: Results) -> str:
    h = bt.facts["primary"]["primary"]
    t = h["totals"]
    lo, hi = RATES.low, RATES.high

    def rng(days: float) -> str:
        return f"{days * lo:,.0f} to {days * hi:,.0f}"

    return "\n".join(
        [
            "## 8. Deaths: an illustration, not an estimate",
            "",
            "Section 8 of the plan allows deaths only as a labelled scenario, using published "
            "rates. *Post hoc:* how those rates become deaths per patient-day was decided "
            "after the outcomes were known (deviation 6). Excess deaths per unmet ICU "
            "patient-day = ICU mortality \u00d7 (mortality "
            "ratio under strain \u2212 1) \u00f7 ICU length of stay:",
            "",
            f"- ICU mortality {RATES.icu_mortality:.1%} (Armstrong et al., 2021).",
            f"- Mortality ratio {RATES.ratio_low:.2f} to {RATES.ratio_high:.2f}: the adjusted odds "
            "ratios of death in hospital-months at the 50th\u201375th and above the 99th "
            "percentile of surge, against below the median (Kadri et al., 2021). Bravata et "
            "al. (2021) found a hazard ratio of 1.94 for ICU patients treated at high COVID ICU "
            "demand. Odds ratios overstate risk ratios at this mortality, so the top of the "
            "range is generous.",
            f"- ICU length of stay {RATES.icu_days:.0f} days, the median outside China (Rees et "
            "al., 2020).",
            "",
            f"That gives {lo:.4f} to {hi:.3f} excess deaths per unmet patient-day. Applied to "
            "the primary window:",
            "",
            table(
                ["Patient-days avoided", "Patient-days", "Illustrative deaths"],
                [
                    *(
                        [
                            [
                                "(f) instead of the best simple rule",
                                n(-h["estimate"]),
                                rng(-h["estimate"]),
                            ]
                        ]
                        if h["estimate"] < 0
                        else []
                    ),
                    [
                        "(f) instead of no surge units",
                        n(t["none"] - t["scenarios"]),
                        rng(t["none"] - t["scenarios"]),
                    ],
                ],
            ),
            "",
            "The rate is applied only to patients above normal capacity, although strain "
            "raises the risk of every patient in a strained ICU; and the studies' strain "
            "measures are not this study's unmet demand. These numbers show orders of "
            "magnitude. They were never used to choose a policy.",
        ]
    )


def limits_section() -> str:
    return "\n".join(
        [
            "## 9. What these results do not show",
            "",
            "- **Strained care, not refused care.** Patients above normal capacity were treated, "
            "in improvised beds, by transfer, or with stretched staff.",
            "- **Undercounted where it matters most.** Reported ICU demand is capped by the "
            "surge capacity each county found; patients boarded elsewhere are missed.",
            "- **Staff.** Units are assumed to arrive staffed, which was the binding limit in "
            "winter 2020\u201321.",
            "- **Free moves.** Units can move every week at no cost; a real plan would limit "
            "week-to-week changes, which would favour stable rules.",
            "- **Revised data.** Every policy is scored on the final archived data, not what "
            "was known on each date.",
            "- **Hindsight.** The windows, K and the lead time were chosen in 2026, knowing "
            "roughly when the waves came, though not tuned on any result.",
            "",
            "The full list is in section 9 of [the analysis plan](analysis_plan.md).",
        ]
    )


FIGURES = (
    ("statewide", "Statewide COVID ICU patients against normal capacity"),
    ("strain", "Strain by county"),
    ("unmet", "Unmet demand with no surge units, by county"),
    ("capacity", "Normal capacity against licensed ICU beds"),
    ("forecast-scores", "Forecast scores by period"),
    ("forecast-fan", "Forecast scenarios against what happened"),
    ("placements", "Where each policy put its units"),
    ("outcomes", "Unmet patient-days by policy"),
    ("h1-weekly", "The H1 difference week by week"),
    ("sensitivity", "The H1 difference in every sensitivity run"),
)


def render(saved: dict[str, Results], cfg: Config) -> str:
    """The whole of docs/results.md."""
    bt, desc, fc, alloc = saved["backtest"], saved["describe"], saved["forecast"], saved["allocate"]
    figures = "\n".join(f"- [{text}](figures/{stem}.png)" for stem, text in FIGURES)
    parts = [
        "# Results",
        "*Generated by `uv run medsupply report` from the saved results; do not edit by hand. "
        "The questions, settings and tests were fixed in [the analysis plan](analysis_plan.md) "
        "before any result existed; its deviations list every later change.*",
        headline(bt),
        scale_section(desc, cfg),
        forecast_section(fc),
        outcomes_section(bt, alloc, cfg),
        comparisons_section(bt, cfg),
        weekly_section(bt),
        sensitivity_section(bt),
        equity_section(bt),
        deaths_section(bt),
        limits_section(),
        "## Figures\n\nEach is also drawn for dark mode (`-dark.png`).\n\n" + figures,
        "## References\n\n" + "\n".join(f"{i}. {r}" for i, r in enumerate(REFERENCES, 1)),
    ]
    return "\n\n".join(parts) + "\n"
