# Surge ICU capacity for California counties

A 2020 school project, rebuilt in 2026. In a COVID-19 surge, the state holds a fixed number of surge ICU units (staffed, equipped ICU beds) and decides each week where they go, a week before they arrive. Which placement leaves the fewest ICU patients above normal capacity? And does a forecast-driven optimizer beat the simple rules a state would actually use?

- The 2020 team entry to the MSBA COVID-19 Analytics Challenge is kept unchanged in [`original-2020/`](original-2020/), with a review of what the rebuild fixes.
- The analysis plan was committed before any result existed: [`docs/analysis_plan.md`](docs/analysis_plan.md). Every later change is listed, dated, in its *Deviations* section.
- Every result below is generated into [`docs/results.md`](docs/results.md); the Riverside example comes from the notebook.
- The full working, with more charts and a county-by-county look at the week that mattered most, is in [`notebooks/medsupply_report.ipynb`](notebooks/medsupply_report.ipynb).

## The short version

1. **The optimizer wins, narrowly.** In the winter 2020–21 wave, with 362 surge units, the optimizer that plans over 500 demand scenarios left 33,922 unmet ICU patient-days. The best simple rule left 34,802. That is 880 fewer (2.5%), with a 95% interval of −2,041 to −219, so the pre-registered hypothesis holds. It did better in 11 of 17 weeks and worse in 2. An oracle that knew the future left 32,716, so the optimizer closed 42% of the gap between the best rule and the best possible.
2. **The simple rule worth having follows today's excess, not today's census.** Sending units in proportion to how far each county is above its normal capacity left 34,802 unmet patient-days. Rules by population, cases or ICU census left 38,712 to 40,925. Most of what forecasting adds comes in the weeks a wave is building: in its best week the optimizer sent 54 units to Riverside, where the excess rule sent 3. During the week those units were there, Riverside peaked 87 patients over its normal capacity.
3. **Planning for uncertainty mattered more than a better forecast.** The same optimizer given only the median forecast left 3,448 more unmet patient-days, about half of that because it left units idle wherever the median said a county would cope. Swapping in the forecast model that scored best in every test window, a post-hoc check outside the hypothesis, changed the result by −297 [−1,181, +315]: no clear gain.
4. **The 2020 method barely beats placing units by population in winter (40,638 against 40,925), and loses to it in Delta and Omicron.** Its growth curves overshoot ICU demand so far that every unit goes to Los Angeles every week. In the Delta wave that helped nobody: 11,423 unmet patient-days, the same as placing no units at all.
5. **The result mostly holds up.**
   - **Delta wave (no verdict):** the optimizer is ahead again, −629 [−1,258, −204].
   - **Omicron wave (no verdict):** it is ahead by less, and the interval includes zero: −272 [−782, +7].
   - **Sensitivity runs:** in the winter wave the estimate is below zero in every one. The interval stays below zero for a smaller or larger stockpile, two weeks' lead, confirmed-only demand, a 28-day capacity baseline and licensed-bed capacity. It does not with a 112-day baseline, or once the optimizer is told to favour vulnerable counties.
6. **Equity has a price, and it is small.** Weighting unmet demand by the CDC's Social Vulnerability Index (at the largest weight tried, λ = 2) cut unmet patient-days in the more vulnerable half of counties from 24,274 to 21,387. The statewide total rose from 33,922 to 34,482.
7. **Deaths, as an illustration only.** With published mortality figures, 880 patient-days of strained ICU care correspond to roughly 5 to 45 deaths. This range is not an estimate: how it was built was decided after the results were known, and it played no part in choosing a policy.

<picture><source media="(prefers-color-scheme: dark)" srcset="docs/figures/outcomes-dark.png"><img alt="Unmet ICU patient-days by policy in three waves. In winter 2020-21: no units 54,646; population 40,925; cases 38,712; ICU census 38,756; current excess 34,802; 2020 method 40,638; optimizer with a point forecast 37,370; optimizer with scenarios 33,922; post hoc GLM variant 33,626; oracle 32,716." src="docs/figures/outcomes.png"></picture>

<picture><source media="(prefers-color-scheme: dark)" srcset="docs/figures/h1-weekly-dark.png"><img alt="Weekly difference between the scenario optimizer and the current-excess rule in winter 2020-21: mostly below zero, largest at about minus 450 patient-days for the decision of 7 December 2020, slightly above zero in two weeks." src="docs/figures/h1-weekly.png"></picture>

## The question

Each Monday the state places K surge units across 56 counties. They arrive 7 days later and stay 7 days. A county's **unmet demand** on a day is its COVID ICU patients above normal capacity, less the units it holds. Summed over counties and days, that is the outcome: patient-days that had to be absorbed by hallway beds, transfers, cancelled surgery and stretched staff.

- **Normal capacity** is each county's median of COVID ICU patients plus available ICU beds over the 8 weeks before a wave: the room it actually had before the surge.
- **K** is 10% of statewide normal capacity: 362 units in winter 2020–21. A county can hold at most as many units as its normal capacity.
- **Policies.** Four simple rules: population, recent cases, ICU census, and current excess. The 2020 growth-curve method. An optimizer given a single median forecast. The main policy: the same optimizer given 500 scenarios. And an oracle that knows the future, as a bound.
- **The optimizer.** Minimizing expected unmet demand under a budget and per-county caps is a separable convex problem, so a greedy algorithm is exact. The tests check it against a mixed-integer solver.
- **Scenarios** come from the forecast model's own past errors. Each scenario is a whole matrix of counties × days, so counties and days move together, as they did in reality.
- **The test.** The model was chosen on summer 2020 and frozen. Every decision then uses only data available the day before. The verdict comes from the winter wave alone: a moving-block bootstrap over weeks, with the best simple rule chosen again in every resample. The Delta and Omicron waves and ten sensitivity runs are reported without a verdict.

<picture><source media="(prefers-color-scheme: dark)" srcset="docs/figures/forecast-fan-dark.png"><img alt="Statewide ICU demand forecasts 8 to 14 days ahead in winter 2020-21: persistence lags the wave, below what happened on the way up and above it on the way down; the pooled GLM follows both turns more closely." src="docs/figures/forecast-fan.png"></picture>

<picture><source media="(prefers-color-scheme: dark)" srcset="docs/figures/sensitivity-dark.png"><img alt="The optimizer minus the best simple rule, as a share of the best rule's total, in each of eleven runs and three waves, with 95% intervals; in the winter wave every estimate is below zero." src="docs/figures/sensitivity.png"></picture>

## What changed since 2020

The 2020 entry asked where to send ventilators to minimize deaths. It projected cases per county with a log-linear fit and turned them into ventilator need with a 15% rate from Michigan. It then fit a death regression per county on a few weeks of data. The allocation itself was never in the repository. The rebuild:

- **Uses ICU beds, not ventilators.** County ventilator counts were never published; ICU census and capacity were, every day.
- **Optimizes unmet ICU demand, not deaths.** County data can't separate a shortage's effect on deaths from how sick a place was.
- **Is a backtest.** Every policy decides with what it would have known, a week ahead, across three waves, and the code runs end to end.

## Data

All public, downloaded on demand and checked against pinned SHA-256 checksums. Nothing under `data/` is committed.

| Source | Used for |
|---|---|
| CDPH, Statewide COVID-19 Hospital County Data | Daily ICU patients and available ICU beds |
| NYT `covid-19-data`, US counties 2020–2022 | Cases, for features and the 2020 method |
| Census Bureau population estimates | The population rule |
| CDC/ATSDR Social Vulnerability Index 2018 | Equity weights |
| HCAI licensed bed counts | A capacity sensitivity analysis |

## Limits

- **Strained care, not refused care.** Patients above normal capacity were treated, just not in normal conditions.
- **Undercounted where it matters most.** Reported ICU demand is capped by the surge capacity each county managed to find.
- **Staff.** Units are assumed to arrive staffed, though staff were the real limit in winter 2020–21.
- **Free moves.** Units move every week at no cost; a real plan would limit week-to-week changes.
- **Revised data.** Policies are scored on the final archived data, not what was known on each date.
- **Hindsight.** The waves, K and the lead time were chosen in 2026, knowing roughly when the waves came, though not tuned on any result.

The full list is in section 9 of the analysis plan.

## Reproduce

Requires [uv](https://docs.astral.sh/uv/).

```bash
uv sync
uv run medsupply download   # about 140 MB of public data into data/raw/, checksums verified
uv run medsupply all        # every stage, then docs/results.md and docs/figures/ (about a minute)
uv run python scripts/run_notebook.py
uv run pytest               # offline, on synthetic data
```

Every setting is in [`configs/default.toml`](configs/default.toml). Each stage saves its results with a fingerprint of the settings, the source code and the library versions, and refuses to load results made from other inputs. Every run writes a record to `data/runs/`.

| Path | What it is |
|---|---|
| `src/medsupply/` | `data/` (download, tidy, checks), `capacity`, `describe`, `forecast`, `allocate`, `backtest`, `report/` |
| `scripts/` | Build and execute the notebook |
| `docs/` | The analysis plan, the generated results and figures |
| `original-2020/` | The 2020 notebooks, Tableau workbook and write-up, unchanged |

## License

MIT; see [LICENSE](LICENSE).
