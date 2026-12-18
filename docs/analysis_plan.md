# Analysis plan

*Written on 2026-12-17, before any model was fit or any outcome was looked at. The data was checked only for the dates and counties it covers. Any later change is listed under [Deviations](#deviations) with its reason; nothing above that section changes once results exist.*

## 1. Question

In a COVID-19 surge, the State of California holds **K** surge ICU units. A unit is one staffed, equipped ICU bed that can be sent to any county that has an ICU. Each week the state decides where its units go. They arrive `lead_days` later (7) and stay for `hold_days` (7). Which placement leaves the fewest **unmet ICU patient-days**? And does a forecast-driven optimal placement beat the simple rules a state would realistically use?

The 2020 project asked the same question about ventilators and deaths. This rebuild changes two things on purpose:

- **The unit is an ICU bed, not a ventilator.** Ventilator counts by county were never published; ICU census and capacity were, daily.
- **The objective is unmet ICU demand, not deaths.** The effect of a shortage on deaths can't be identified from county data, because sicker places both fill their ICUs and have more deaths. Section 8 turns unmet demand into deaths, but only as a labeled scenario.

## 2. Data

All of it is public. Each file is downloaded by `medsupply download` from a pinned URL, and its SHA-256 is recorded. Nothing is committed.

| Name | Source | Used for |
|---|---|---|
| `hospital` | CDPH, Statewide COVID-19 Hospital County Data (data.chhs.ca.gov, archived), daily from 2020-03-27, 56 counties | ICU demand and capacity |
| `cases` | NYT covid-19-data, `us-counties-2020/2021/2022.csv`, filtered to California by state *and* county | Case-based features; the 2020 method |
| `population` | Census Bureau PEP, county totals (vintage 2023, 2020 base) | Rates per 100k; the population rule |
| `svi` | CDC/ATSDR Social Vulnerability Index 2018, California counties (ranked within the state) | Equity weights |
| `beds` | HCAI, licensed and certified healthcare facility bed types and counts | A reference point for capacity, and a sensitivity analysis |

**Counties.** The allocation covers the 56 counties in the hospital data (Alpine and Sierra have no hospital). A county can hold at most `⌊cap_ratio × C_i⌋` units, so a county with almost no normal capacity effectively can't receive any. Its patients are treated elsewhere and are already counted there.

## 3. Definitions

**Dates.** A decision is made on date *t*. It uses only data dated on or before `t − report_lag_days` (*t − 1*), called the *last observed date*. The units placed cover the held days `t + lead_days … t + lead_days + hold_days − 1`, which is *t + 7 … t + 13*. Counted from the last observed date, the forecast horizons are 8 to 14 days. `report_lag_days` applies to every policy and to capacity, not only to forecasts.

For county *i* on day *d*:

- **Demand, `D_id`:** COVID ICU patients, confirmed plus suspected. A missing suspected count is taken as 0. Suspected-patient reporting thinned out over 2021–22, so a sensitivity analysis uses confirmed patients only.
- **Normal capacity, `C_i`:**
  - Computed once per test window, as the median of `D_id` plus available ICU beds over the `baseline_days` (56) days ending on the window's first last-observed date.
  - That sum is staffed ICU beds minus non-COVID ICU patients: the ICU room for COVID patients that the county actually had before the wave.
  - It stays fixed within a window, so beds added during the surge are not counted as normal capacity.
  - It depends on the non-COVID census at the time. That census is high in the spring 2021 baseline (Delta), when deferred care came back, and in the autumn 2021 baseline (Omicron), when staffing was short.
  - Each window's `C` is reported next to licensed ICU beds (HCAI), so readers can see how much it moves.
- **Unmet demand, `U_id(x) = max(0, D_id − C_i − x_i)`,** in patient-days, where `x_i` is the number of units the county holds on day *d*.
  - It counts patients above normal capacity, who had to be absorbed by improvised surge measures: hallway beds, transfers, cancelled surgery, stretched staffing.
  - It is not "patients who went without care". See section 9 for why it is also undercounted.
- **K:** `⌊k_share × Σ_i C_i⌋` for each window, using that window's own capacity. The primary `k_share` is 0.10; 0.05 and 0.20 are also run.
- **Decision dates:** every Monday within a test window. Units can move every week. Moving them has no cost in this model, which is a stated limitation.

## 4. Periods

| Period | Dates | Role |
|---|---|---|
| Development | Data from 2020-05-01 to 2020-10-31. Decision dates are Mondays from `dev_score_start` (2020-07-06) to 2020-10-26 (17 dates). See deviation 1. | Build features and choose the forecast model. Includes the summer 2020 wave. |
| **Primary test** | Decisions 2020-11-02 to 2021-02-22 (17 weeks) | The winter 2020–21 wave. The verdict is decided here. |
| Secondary test 1 | 2021-07-12 to 2021-09-27 (12 weeks) | The Delta wave |
| Secondary test 2 | 2021-12-13 to 2022-02-14 (10 weeks) | The Omicron wave |

The choice of forecast model is frozen at the end of development. During the test windows, the chosen model is **refit at every decision date** on all data up to the last observed date. Nothing is ever fit on the future. All settings are fixed in `configs/default.toml` before results; development only picks one of the candidates below.

## 5. Forecasts (`forecast`)

**Target:** daily demand `D_id` for each held day, at horizons of 8 to 14 days from the last observed date. Forecasts are made on the scale `log1p(D)`, since `D = 0` is common in small counties.

**Candidates:**
1. **Persistence:** the last observed demand.
2. **Local trend:** the county's growth rate in `log1p(D)` over the last `history_days` (14 days), from a least-squares slope, projected forward.
   - The rate is shrunk toward the statewide rate: `r̃_i = (n_i r_i + n0 r_state) / (n_i + n0)`.
   - `n_i` is the county's mean demand over the same 14 days, and `n0 = shrink_n0` (10 patients).
   - A small county's own rate is mostly noise, so the statewide rate dominates there.
3. **Pooled negative-binomial GLM:**
   - It models log E[D at horizon h] from: `log1p` of current demand; its 7- and 14-day changes; `log1p` of cases per 100k over the last 7 and 14 days, and the change between them; and the statewide growth rate of ICU demand.
   - One model is fit per horizon, across all counties. Pooling avoids the 2020 problem of one regression per county on about a dozen weekly rows.

**Uncertainty: scenarios from past errors.**
- For every model, forecasts are also made from **every day** (not just Mondays) since `dev_start + history_days`.
- The *error pool* for a decision on date *t* holds every forecast origin whose full horizon (8 to 14 days ahead) had been observed by *t*'s last observed date. It is an expanding window, and in the test windows it includes errors from earlier windows, since by then they are past data.
- A scenario takes one origin's **whole error matrix**: counties × horizons on the `log1p` scale, added to the current forecast and transformed back. So counties and days move together, as they did in reality.
- `forecast.scenarios` (500) origins are drawn with replacement.
- The pool size is reported for every decision. At the first development decision date, 39 origins are available; by the primary test, 158. The exact convention is in deviation 2.
- If the summer errors understate the winter spread, scenario coverage in the test shows it, and it is reported.

**Choosing the model:**
- Each candidate is scored on the development decision dates by the **CRPS of its scenarios on raw patient counts**, summed over counties and held days. The lowest total wins.
- Summing raw counts weights large counties most. That is intended, since they carry most of the unmet patient-days that the outcome counts.
- Interval coverage (50% and 90%) is reported for every candidate.
- If the GLM fails to beat persistence in development, that is reported, and the winner is used whichever it is.

## 6. Allocation policies (`allocate`)

Every policy respects `0 ≤ x_i ≤ ⌊cap_ratio × C_i⌋` and `Σ x_i ≤ K`, with whole units.

**Proportional rules:**
- Shares are computed over the counties that still have room. Units beyond a county's cap are handed out again among the rest (water-filling) until all K are placed or every county is full.
- Rounding uses largest remainders. Ties go to the county that comes first alphabetically.

| Policy | Rule |
|---|---|
| (a) population | In proportion to county population |
| (b) cases | In proportion to cases in the last 14 days |
| (c) ICU census | In proportion to current COVID ICU demand |
| (c′) current excess | In proportion to current excess demand `max(0, D − C)`. If no county is above capacity, this falls back to (c). |
| (d) 2020 growth method | Each county's growth rate from a log-linear fit to cumulative cases since its first case, on calendar days (the first 2020 notebook's version, California counties only). Projected demand on held day *d* is a share × the projected new cases in the `stay_days_2020` (14) days ending on *d*. The 2020 death regression is not rebuilt. See `original-2020/README.md`. |
| &nbsp;&nbsp;(d-lit) | Share = 0.15, the 2020 value. Reported, but it mostly tests that constant, which overstates ICU need about tenfold. |
| &nbsp;&nbsp;(d-cal) | Share = statewide ICU census ÷ trailing 14-day cases, averaged over the development period. This isolates the growth method, and is the one compared below. |
| (e) optimizer, point forecast | The optimizer below, given only the median forecast. If persistence wins model choice, this is close to (c′). |
| (f) **optimizer, scenarios** | The optimizer below, given all scenarios. **This is the main policy.** |
| (g) oracle | The optimizer given the true future demand. It is a bound that no real policy can reach. |

**The optimizer** minimizes `(1/S) Σ_s Σ_i Σ_d w_i · max(0, D_isd − C_i − x_i)`.
- Each term is convex and non-increasing in `x_i`. The objective is separable across counties, and the constraints are a budget plus per-county caps.
- This is a separable convex resource-allocation problem, so a **greedy** solution is exact. It adds one unit at a time to the county with the largest drop in expected weighted unmet demand. This holds for any weights `w_i ≥ 0`, for any number of scenarios, and with whole units and caps.
- Greedy is the solver. A HiGHS mixed-integer program (`scipy.optimize.milp`) solves the same problem in the tests, and the two must agree.
- Ties go to the county that comes first alphabetically.
- A unit whose expected gain is zero is left unplaced, because placing it cannot reduce the expected objective. The number of unplaced units is reported.

**Weights:** `w_i = 1 + λ × SVI_i`, where `SVI_i` is the county's 2018 percentile within California. λ = 0 is the primary setting; λ ∈ {0.5, 1, 2} trace the trade-off between equity and efficiency. The trade-off is reported on two outcomes: total unmet patient-days, and unmet patient-days in counties above the SVI median.

## 7. Evaluation (`backtest`)

**Outcome:** realized unmet ICU patient-days under each policy's placement and the demand that actually occurred, summed over counties and held days, then over a window's decision dates.

**Primary hypothesis.** Decided only on the primary window, with the primary K, lead 7 and λ = 0:

> **H1.** Policy (f) leaves fewer unmet ICU patient-days than the **best** of the simple rules (a), (b), (c) and (c′).

- The test statistic is (f) − best simple rule, in total unmet patient-days over the window. "Best" is chosen after the fact, on the same window.
- The 95% interval comes from a moving-block bootstrap over decision dates: blocks of 3 weeks, 2000 resamples. The best simple rule is re-chosen inside every resample.
- **H1 holds only if the whole interval is below 0.**
- With 17 dates, about 6 blocks, the interval is rough. Alongside it, every week's difference is reported, together with an exact sign-flip test on the weekly differences against the overall best simple rule.

**Reported, without a verdict:**
- (f) vs (e): what accounting for uncertainty is worth.
- (f) vs (d-cal) and (d-lit): the gain over the 2020 method.
- Share of the gap closed: (best simple − f) / (best simple − oracle).
- The same comparisons on both secondary windows.
- Sensitivity:
  - each K share and lead 14
  - each λ
  - confirmed-only demand
  - `baseline_days` of 28 and 112
  - capacity at licensed ICU beds (HCAI) × the statewide median share of ICU beds free for COVID patients in the baseline
- Forecast scores in the test windows (CRPS and coverage).

An honest negative result is a valid result. If a simple rule wins, the write-up says so and looks for the reason.

## 8. Deaths: a labeled scenario only

The death figure is shown only as a range:
- It is the unmet ICU patient-days avoided, times a range of excess-mortality rates per patient-day of strained care.
- The rates come from published studies, are cited, and are not estimated here.
- It is printed as an illustration next to the main result, and never used to choose a policy.

## 9. Known limitations, stated up front

- **"Unmet" means strained care, not refused care.** Patients over normal capacity were treated.
- **Censoring.** Reported demand is capped by the surge capacity each county actually found. Patients boarded in emergency departments or wards may not be counted as ICU patients, and some counties (Imperial, for example) moved patients out. Unmet demand is undercounted exactly where it matters most. Transfers between counties are already part of the reported demand.
- **Revisions.** The data is the final archived version, not what was known on each date. Every policy is scored on revised data and the forecasts benefit slightly. All policies see the same data, so the comparison stays fair, but absolute numbers are a little optimistic.
- **Staffing.** Staff, not beds, was the binding limit in winter 2020–21. Units are assumed to arrive staffed.
- **Moving units has no cost.** A real plan would limit week-to-week changes.
- **Hindsight.** K, the cap, the test windows and the lead time were chosen in 2026, knowing roughly when the waves happened. They were not tuned on results, but they are not blind to history either.

## 10. Reproducibility

- **Settings:** every setting is in `configs/default.toml`, checked on load.
- **Saved results:** every stage saves its results under `data/results/<stage>/` with a fingerprint of the config, the source code and the library versions. It also records the checksums of the inputs it read, and loading refuses results made from other inputs.
- **Run records:** every run writes a record (config, input checksums, git commit, versions) to `data/runs/`.
- **Seed:** `run.seed`.

## Deviations

1. **Development starts on 2020-05-01, not 2020-04-01, and scoring on 2020-07-06, not 2020-06-01.**
   - *Changed:* 2026-12-17, in step 2 (the data layer), before any model was fit or any outcome was looked at.
   - *Why:*
     - The data checks found that Sutter County's ICU fields are blank from 2020-04-02 to 2020-04-23, except 2020-04-05. It reported zeros on 2020-03-29 to 04-01, and every day from 04-24.
     - Every forecast origin needs a complete county set over its 14 days of history. With development starting on 2020-04-01, the fatal check "no missing ICU patient counts from the development start" fails.
     - Two alternatives were rejected. Reading Sutter's blank days as 0 (it has no licensed ICU beds and reports 0 almost every day) would invent data. Dropping Sutter would change the county set.
   - *New scoring date:* scoring starts on the first Monday whose error pool, at the primary lead, has at least 35 origins. That is 2020-07-06, with 39 origins; 2020-06-29 would have had 32. The threshold of 35 was set on the same day, with no results, to keep the pool comfortably above the original plan's "about 30".
   - *Effect:* the primary test starts with 158 origins. There are 17 development decision dates, still including the summer 2020 wave.
   - *What didn't change:* the test windows.
2. **Clarifications, made in step 2 before any model was fit.** They pin down details the plan left open.
   - *Origins and the pool:*
     - An origin *o* uses data from *o − 13* to *o* (14 days), so the first origin is `dev_start + 13` (2020-05-14).
     - For a decision on date *t* with lead L, an origin is in the pool if `o + L + hold_days − 1 + report_lag_days ≤ t − report_lag_days`. That is, its last horizon had been observed by *t*'s last observed date.
     - At lead 7, the pool holds 39 origins on 2020-07-06 and 158 on 2020-11-02. At lead 14 (horizons 15 to 21) it holds 32 and 151.
   - *Case features:* counts over 7 and 14 days are differences of the cumulative count, floored at 0. They are not sums of daily new cases. The NYT file has 379 county-days where the running total falls, so daily new cases are clipped at 0, and summing them would overcount.
   - *Capacity when available beds are missing:*
     - `C_i` is the median over baseline days on which both COVID ICU patients and available beds were reported.
     - For the primary `baseline_days` (56), every county reports both on every baseline day of every window. This is a fatal check.
     - In the 112-day sensitivity baseline for the primary window, 63 county-days in counties without ICUs lack available beds, and those days are skipped.
   - *Licensed ICU beds (HCAI):*
     - The register is a live, present-day snapshot (2026-12-17). Its sensitivity analysis compares 2020–22 demand with today's licensing, not 2020's, and it can't be re-downloaded once the register changes.
     - "Licensed ICU" counts the intensive-care and coronary-care bed types. Pediatric intensive care, burn and acute respiratory care are left out, although CDPH's available-bed counts may include some of them.
   - *Suspected patients (added in step 3, after the descriptive tables existed; it changes no setting):* section 3 expected suspected-patient reporting to thin out over 2021–22. Missing counts did not increase within the study period (2020-05-01 to 2022-03-06). The one missing county-day is Sacramento on 2021-04-23, where the raw file reports −2 and step 2 set it to missing; none falls in a test window. The raw file's first gap is 2022-09-13, after the study ends. What did fall is the suspected share of demand: about 17% in spring 2020 and about 3% from 2021 on. The confirmed-only sensitivity analysis stays as planned. It now tests the definition of demand, and under it C falls too, because suspected patients then count as non-COVID occupancy.
   - *Fractional capacity (added in step 3):* C is a median, so it can end in .5 and unmet demand can come in half patient-days. C stays unrounded; units and caps are whole numbers, as section 3 defines them.
3. **Forecast clarifications, made in step 4 before any forecast was scored.** They pin down details section 5 left open; none changes a setting.
   - *Refitting:* every model is refit at every forecast origin, daily, on all data observed by that origin. For the GLM at horizon *h*, a training row is a county and an earlier origin *o′* with `o′ + h ≤ o`. The plan's "refit at every decision date" is the weekly subset of this.
   - *The GLM's first forecast:* the GLM forecasts from the first origin at which every horizon has at least 7 training origins (7 × 56 rows). Before that it has no forecast, so its error pool starts later and is smaller than the other models' at the first development dates. Pools are kept per model and reported; the GLM is not given errors it could not have had. Deviation 1's bar of 35 origins was set on the common pool (persistence and local trend); the GLM's pool is 19, 26 and 33 on the first three development dates.
   - *GLM fitting:* a Poisson fit by iteratively reweighted least squares gives the mean; the negative-binomial dispersion α is then set by the method of moments, `max(0, Σ((y − μ)² − μ) / Σ μ²)`, and the fit is repeated with weights `μ / (1 + αμ)`. A ridge of 1e-6 keeps the solve stable. Each fit starts from the previous origin's coefficients, and fits that fail to converge in 50 iterations are counted. The point forecast is `log1p(μ)`.
   - *GLM features at origin o:* `log1p(D_o)`; `log1p(D_o) − log1p(D_{o−7})`; `log1p(D_o) − log1p(D_{o−13})` (the change across the 14-day history); `log1p` of cases per 100k in the 7 and the 14 days to *o* (from the cumulative count at *o*, *o − 7* and *o − 14*); the 7-day value minus `log1p` of cases per 100k in the 7 days before; and the statewide growth rate below. Plus an intercept.
   - *Growth rates:* the least-squares slope of `log1p(D)` on day number over *o − 13 … o*. The local-trend forecast starts from that line's fitted value at *o*, not the last observation, and adds `r̃ × h`, floored at 0 on the log1p scale. The statewide rate uses `log1p` of statewide demand.
   - *A cap on every point forecast:* twice the largest single-county demand observed by the origin. It only guards against runaway extrapolation, and how often it binds is reported.
   - *Scenarios:* draws come from `numpy.random.default_rng([run.seed, decision date as an ordinal, lead])`, so every model gets the same random stream at a decision date and every run is repeatable. Persistence and the local trend share a pool, so they draw the same origins; the GLM's pool can be smaller, so its draws can differ. Scenarios are expm1 of the log forecast plus the drawn error matrix, floored at 0.
   - *CRPS* is computed exactly for the 500-member ensemble, `mean|X − y| − ½ mean|X − X′|`. Coverage counts county-days whose actual count lies within the central 50% and 90% of the scenarios, ends included. Because a county-day with 0 patients and all-zero scenarios counts as covered, 90% coverage is also reported weighted by patients.
   - *Confirmed-only demand:* the forecasts for that sensitivity analysis are made in step 6 with the same code.
   - *Added after scoring (2026-12-18), reported and not used:* leaving out the three development dates on which the GLM's pool was under 35 changes the development order to local trend, GLM, persistence. The model choice stays persistence, as the rule above decided it before any score was seen.
4. **Allocation clarifications and one post-hoc policy, made in step 5 before any allocation was computed.** Written 2026-12-18, after the step 4 forecast scores were known (deviation 3's last bullet) and before any placement or outcome existed.
   - *(f-glm), post hoc and exploratory:* the optimizer given the pooled GLM's scenarios. It is added because the GLM scored best in every test window while persistence was chosen in development. It shows what the better forecast would have been worth. It is never part of H1, never "the best rule", and is labelled post hoc wherever it appears. Policy (f) keeps the frozen choice, persistence.
   - *How (d) places units:* the 2020 repository has no allocation code (it was likely done in Excel Solver). Here (d) gives its projected demand to the same optimizer as (e), as a single scenario, so (d) and (e) differ only in the forecast.
   - *(d)'s growth fit:* a least-squares line through log cumulative cases against calendar day, over every day from the county's first case (or the first day of data, 2020-03-27, if later) to the last observed date, using days with at least one cumulative case. Projected cumulative cases are the exponential of that line, and projected new cases over the 14 days ending on *d* are the difference of the projection at *d* and *d − 14*. A county with fewer than 2 such days is projected to have 0. (d-cal)'s share is the mean, over development days, of statewide ICU demand ÷ statewide cases in the trailing 14 days (by the cumulative difference).
   - *(e)'s median forecast:* the median, county-day by county-day, of the chosen model's 500 scenarios.
   - *(g), the oracle:* the optimizer given the reported demand on the held days.
   - *Proportional rules:* scores are taken on the last observed date: population; cases over the 14 days to it (cumulative difference, floored at 0); demand; demand minus normal capacity, floored at 0. Counties with a zero score get nothing. If every county with room has a zero score, the remaining units are left unplaced and counted.
   - *(c′)'s leftover units (changed the same day, after placements were first computed and before any outcome was):* as first written, (c′) left units unplaced once the counties over capacity reached their caps: 1,397 unit-weeks in the primary window. Spare units can only lower a rule's unmet demand, so leaving them idle would flatter (f) against the best simple rule. (c′) now hands those units out by (c), current ICU census, among counties with room. This also covers section 6's fallback when no county is over capacity. The change can only make H1 harder to pass.
   - *Greedy ties:* gains are rounded to 1e-9 before comparing, so floating-point noise never decides a tie. Equal gains then go to the unit with more expected weighted excess still above its level, `mean_s Σ_d w_i max(0, D − C − x)`, and only then alphabetically, as section 6 says. *(Changed the same day, after placements were first computed and before any outcome was.)* The review found that (d)'s projections exceed the caps almost everywhere, so every unit had the same maximal gain: all of (d)'s unit-weeks, and 2,534 of (e)'s in the primary window, were being decided by alphabetical order (Alameda filled first; Los Angeles got none). The new key changes no policy's objective value; it only chooses between equally good placements, in favour of the larger shortfall.
   - *(e)'s idle units:* the median scenario often puts a county under capacity, so (e) leaves many units unplaced: they have zero expected gain against its single forecast. This follows section 6, but it means (f) vs (e) mixes "accounting for uncertainty" with "using the whole budget". Step 6 reports how much of the difference comes from the units (e) left idle.
5. **Evaluation clarifications, made in step 6 before any outcome was computed.** Written 2026-12-18. Step 5's placements existed; no realized unmet demand had been computed for any policy, in any window.
   - *Outcome:* for each decision, `Σ_i Σ_d max(0, D_id − C_i − x_i)` over its 7 held days, with the reported demand. Consecutive decisions hold units on consecutive, non-overlapping weeks, so a window's total is the sum of its weeks. A reference with no surge units at all is computed the same way and shown, but it is not a policy.
   - *Bootstrap:* moving blocks over decision weeks. Each resample draws ⌈n / 3⌉ blocks of 3 consecutive weeks, each starting at one of the n − 2 possible weeks with equal chance, joins them and cuts the result to n weeks. The interval is the 2.5th to 97.5th percentile of 2000 resamples. The generator is `default_rng([run.seed, n])`, so every comparison in a window uses the same resamples. Inside each resample the best simple rule is the one with the lowest total; ties go to the earlier of (a), (b), (c), (c′).
   - *Sign-flip test:* exact, over all 2ⁿ sign patterns of the weekly differences between (f) and the overall best simple rule, with their sum as the statistic. Because H1 is directional, the one-sided p-value (that (f) is lower) is reported first; the two-sided one is reported too. Neither decides H1: the interval does.
   - *(e)'s idle units:* a reference "(e) with its idle units placed" adds to (e) the units it left unplaced, handed out by current ICU census among counties with room (the same rule as (c′)'s leftovers). Then (f) − (e) = [(f) − (e) filled] + [(e) filled − (e)], and the second term is the part that comes from the idle units. The filled version is a decomposition device, not a policy.
   - *Share of the gap closed* is left missing when the best simple rule already equals the oracle. *(Clarified after the outcomes were computed; no reported number changes:* the code also leaves it missing if the best simple rule were below the oracle, which can only happen in a λ run, where the oracle minimizes the weighted total. It did not happen.)
   - *Sensitivity runs* each change one thing from the primary setting (K share 0.10, lead 7, λ = 0, a 56-day baseline, confirmed plus suspected demand, CDPH capacity). Every run covers all three windows and every policy, and reports the same comparisons as the primary run, without a verdict.
     - *K:* shares 0.05 and 0.20.
     - *Lead 14:* the same decision dates; units arrive 14 days later and stay 7. Forecasts, error pools and the 2020 method all use the lead-14 horizons (15 to 21 days).
     - *λ = 0.5, 1, 2:* the weights change the policies that use the optimizer, (d), (e), (f) and (g); the proportional rules don't use weights. Outcomes are reported unweighted, weighted, and in the counties above the SVI median (the 56 counties' within-state percentiles, strictly above the median). The comparisons use the unweighted total, as in H1.
     - *Confirmed-only:* demand, capacity, K, forecasts and their error pools, (d-cal)'s share and the outcomes all use confirmed patients. The forecast model stays persistence; it is not chosen again.
     - *Baseline of 28 and 112 days:* C, K and caps follow from the other baseline.
     - *Licensed beds:* `C_i = licensed_i × m`, where `m` is the median, over the window's 56 baseline days, of statewide (demand + available ICU beds) ÷ statewide licensed ICU beds. K and caps follow from that C. A county with no licensed ICU beds gets no capacity and no units, so all of its demand counts as unmet under every policy.
   - *Deaths (section 8)* and the forecast scores in the test windows are reported in step 7 (the write-up). No result in this step depends on them.
6. **How section 8's death range is built, decided in step 7 after every outcome was known.** Written 2026-12-18. Section 8 said the rates would come from published studies, but not how a study's mortality ratio becomes deaths per unmet patient-day. The conversion used is excess deaths per unmet patient-day = ICU mortality × (mortality ratio under strain − 1) ÷ ICU length of stay. The inputs are ICU mortality 35.5% (Armstrong et al., 2021), mortality ratios 1.11 to 2.00 (Kadri et al., 2021, adjusted odds ratios across surge levels; Bravata et al., 2021, found 1.94) and a 7-day ICU stay (Rees et al., 2020). Only the ratio is varied, because it is the least certain input. The range was chosen knowing the patient-days it would be applied to, which is one more reason it is labelled an illustration and never used to choose or rank a policy. Full references are in `docs/results.md`.
