# The 2020 project

*Kept unchanged as the starting point of this rebuild. This was a team entry to the MSBA COVID-19 Analytics Challenge in April 2020, written in about two weeks from roughly six weeks of data. The team's write-up is in [`writeup-2020.md`](writeup-2020.md).*

| File | What it does |
|---|---|
| `calculating-rates.ipynb` | Reads NYT county cases. Fits a line to log(cumulative cases) per county to get a growth rate, projects one week ahead, and builds weekly case and death totals. |
| `ca_county_hospitals.ipynb` | Sums Definitive Healthcare hospital beds and ICU beds by county, and averages ventilator use. |
| `ventilator-model.ipynb` | Fits ordinary least squares (OLS) of cumulative deaths on two terms from the objective `f(TV) = ω + γ·R·(1−CV/Vmax)² + ν·IR·(1−CV/Vmax)²`, separately for each county. |
| `ca_county_vizs.twb` | Tableau maps, read from an Excel sheet that isn't in the repository. |

## What the rebuild fixes

A review in 2026 found the problems below. The rebuild's [analysis plan](../docs/analysis_plan.md) says how each one is handled.

**It can't be rerun**
- The allocation itself was never in the repository. No notebook solves the optimization; it was likely done in Excel Solver.
- `ventilator_model_data.csv`, the input of `ventilator-model.ipynb`, isn't produced by any notebook, and the Tableau workbook's Excel source is missing.
- The Definitive Healthcare bed layer that the hospital notebook reads could no longer be found as an open download in 2026.

**Problems that change the results**
1. **The death model can't inform the decision.**
   - It is fit separately for each county on about a dozen weekly rows, regressing cumulative deaths on an intercept and two terms, v1 and v2.
   - 17 of the 55 counties come back with all coefficients 0 and p-values NaN, because they had no deaths yet.
   - In every county, v1 is the same in every row: it is built from the available and maximum ventilator counts, which don't change. So v1 is perfectly collinear with the intercept, and neither of them is identified.
   - The fitted intercept is always about −v1 times v1's coefficient. Alameda shows this: −319.9 / 4.344 = −73.6, and v1 = 73.60. The tiny p-values on both are artefacts of that collinearity.
   - The only term that varies, v2 (driven by case growth), mostly gets a negative coefficient, which would mean more cases, fewer deaths.
   - The squared shortage term is assumed, not tested.
2. **The growth rate is fragile.**
   - It fits log(cumulative cases) from each county's first case, so the first few cases dominate the fit and a single unchanging exponential is assumed.
   - One notebook counts calendar days and the other counts rows, so gaps in reporting change the answer.
   - The growth fit in `calculate_rate_of_infection` is given the whole US table and filters by county name only. California counties that share a name with counties elsewhere (Orange, Lake, Kings, Butte and others) are fitted on several states' cases mixed together.
   - The saved `weekly_rate` is the observed rise in cumulative cases within each week, divided by 7: an average daily count, not a rate. The one-week projection the function computes (`avg_next_week_rate`) is never saved.
   - Weeks are labeled with ISO week numbers (`dt.week`), but grouped with weeks that end on Mondays, so a week's label and its rows don't line up.
3. **The risk index is noise.** No notebook contains this step; it is described in the write-up. As described, each county's score resamples the same national CV19 Index sample, with only the sample size scaled by population. In expectation every county gets the national average, so the differences between counties are sampling noise.
4. **Ventilators are proxied by all hospital beds.** Licensed and staffed bed counts are used as the "maximum ventilators", far more than the ICU beds that actually had ventilators.
5. **No test against what happened.** Nothing checks whether the allocation would have beaten a simple rule.

**What is kept.** The framing, a fixed stock shared across counties under a budget and non-negativity constraints to minimize harm, is the right shape for the problem. The rebuild keeps it, and keeps the 2020 growth-rate method as one of the policies it compares (policy (d) in the plan).
