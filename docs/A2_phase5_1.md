# AI Pipeline 2 — Phase 5.1 Report: Baselines

**Project:** Data-Driven Public Transportation Emissions Analytics and Decision Support Platform (24CSAI)
**Pipeline:** AI 2 — Emissions outlook (agency-year bus CO₂ forecast, 1–2 years ahead)
**Phase:** 5.1 — Baselines
**Author:** Omar Hazem
**Date:** 5 Dec 2026
**Code:** `src/ai2/baselines.py` (`python -m src.ai2.baselines`), using the frozen spec `src/ai2/eval_spec.json` (Phase 5.0)
**Outputs:** `data/interim/ai2_phase5_1/` (forecasts, scores, by year, by group, MBTA, summary)

---

## 1. Summary

Phase 5.1 measures the opponent: the three simple guesses (baselines), run on every backtest window of the frozen
spec. They have nothing to learn or tune, so scoring them on the test years does not influence any model choice.

**"Same as last year" (N0) is the best simple guess at every horizon, on the practice and the test years.** That
gives AI 2's exact bar:

| Horizon | Best baseline | Its error (cMAPE), test 2023–2025 | AI 2 must reach (minimum, −5%) | Stretch (−10%) |
|---|---|---|---|---|
| **1 year** | N0 | **9.24%** | **8.78%** | 8.32% |
| 2 years | N0 | 12.86% | 12.22% | 11.58% |
| 3 years | N0 | 15.83% | (T4: must beat N0 and N1) | — |

![Baselines on the test years](figures/ai2_05_baselines_test.png)

What we learned:
1. **N0 wins clearly.** It is 36–42% better than the trend guesses, and the statistical check confirms it (section 3).
2. **The trend guesses fail on the test years because of COVID.** Their 5-year history includes the 2020–2021 dip,
   so they predict a further fall of about 8% when CO₂ actually grew by 1–2% (section 4). **Lesson for AI 2:** it must
   treat COVID years carefully, or it will make the same mistake.
3. **Where AI 2 can win:** agencies whose fleets are changing. N0 is weakest for electric fleets (15.7% error) and
   gasoline fleets (13.8%), and best for large agencies (6.4%), which are hard to improve on (section 5).

---

## 2. Words used

| Term | Meaning |
|---|---|
| **N0** | Next year = this year |
| **N1** | Continue the agency's straight-line CO₂ trend (last 5 usable years) |
| **N2** | Continue the revenue-miles trend × the CO₂-per-mile trend |
| **cMAPE** | Average % error, each agency-year capped at 100% (primary metric, Phase 5.0) |
| **MAPE** | The same without the cap |
| **Median APE** | The error of the typical agency |
| **WAPE** | Total error / total CO₂: big agencies count more |
| **Total error** | Sum of all forecasts vs sum of actual CO₂: negative = forecasts too low |

---

## 3. All results

### 3.1 Test years (targets 2023–2025)

| Horizon | Method | Rows | cMAPE | MAPE | Median APE | WAPE | Total error |
|---|---|---|---|---|---|---|---|
| 1 year | **N0** | 1,129 | **9.24%** | 10.04% | 5.94% | 6.40% | −2.3% |
| | N1 | 1,129 | 14.71% | 15.53% | 10.75% | 11.91% | −9.1% |
| | N2 | 1,129 | 14.41% | 15.25% | 10.56% | 11.57% | −8.8% |
| 2 years | **N0** | 1,110 | **12.86%** | 13.75% | 8.63% | 10.11% | −4.4% |
| | N1 | 1,110 | 22.27% | 23.17% | 17.24% | 19.96% | −17.4% |
| | N2 | 1,110 | 21.30% | 22.23% | 16.91% | 19.00% | −16.7% |
| 3 years | **N0** | 1,091 | **15.83%** | 19.75% | 11.39% | 12.22% | −3.5% |
| | N1 | 1,091 | 26.93% | 31.03% | 20.09% | 23.73% | −18.8% |
| | N2 | 1,091 | 25.77% | 29.80% | 19.80% | 22.63% | −18.0% |

**Is N0 really better?** The bootstrap over agencies (Phase 5.0 rule) says yes, at every horizon:

| Horizon | N0 vs N1 (95% interval) | N0 vs N2 (95% interval) |
|---|---|---|
| 1 year | −37% (−41% to −33%) | −36% (−40% to −32%) |
| 2 years | −42% (−46% to −38%) | −40% (−43% to −35%) |
| 3 years | −41% (−45% to −37%) | −39% (−42% to −34%) |

On the test years the capped and uncapped errors are close (9.2% vs 10.0% at one year). Few test agencies had their
CO₂ collapse, so the cap changes little here.

### 3.2 Practice years (targets 2018–2022)

| Horizon | Rows (non-COVID) | N0 | N1 | N2 | N0 with COVID years |
|---|---|---|---|---|---|
| 1 year | 1,129 | **8.54%** | 11.38% | 11.21% | 11.57% |
| 2 years | 732 | **12.66%** | 17.12% | 16.95% | 18.15% |
| 3 years | 368 | **25.50%** | 29.70% | 28.82% | 25.39% |

The test years are slightly harder than the normal practice years (9.2% vs 8.5% at one year), because agencies were
still recovering from COVID in 2023–2025.

### 3.3 By target year (cMAPE, N0 / N1 / N2)

| Target year | 1 year | 2 years | 3 years |
|---|---|---|---|
| 2018 | 7.1 / 9.7 / 9.6% | — | — |
| 2019 | 7.4 / 9.6 / 9.7% | 9.9 / 14.9 / 14.8% | — |
| 2020 (COVID) | 18.2 / 20.1 / 19.8% | 20.9 / 24.1 / 23.8% | 22.2 / 29.0 / 28.6% |
| 2021 (COVID) | 14.0 / 17.3 / 17.0% | 26.1 / 28.9 / 28.2% | 28.4 / 32.7 / 32.3% |
| 2022 | 11.1 / 14.8 / 14.4% | 15.4 / 19.4 / 19.1% | 25.5 / 29.7 / 28.8% |
| **2023** | **9.1** / 16.2 / 15.4% | **13.7** / 21.0 / 20.0% | **16.7** / 22.8 / 22.3% |
| **2024** | **8.8** / 15.1 / 14.7% | **12.0** / 23.4 / 22.1% | **16.0** / 27.0 / 25.9% |
| **2025** | **9.8** / 12.9 / 13.1% | **12.9** / 22.4 / 21.8% | **14.9** / 31.0 / 29.0% |

---

## 4. Why the trend guesses fail on the test years

US bus CO₂ (usable agencies) by year, in million tonnes:

| 2015 | 2016 | 2017 | 2018 | 2019 | 2020 | 2021 | 2022 | 2023 | 2024 | 2025 |
|---|---|---|---|---|---|---|---|---|---|---|
| 5.06 | 5.24 | 5.13 | 5.05 | 5.03 | **4.37** | **4.11** | 4.16 | 4.22 | 4.39 | 4.49 |

A forecast made in 2022 or 2023 draws its straight line through the last 5 years, which include the COVID drop. The
line therefore keeps pointing down:

| Forecast made in | Real change next year (median agency) | What N1 predicted (median agency) |
|---|---|---|
| 2022 | +0.7% | −7.8% |
| 2023 | +2.2% | −7.9% |
| 2024 | +1.7% | −1.4% |

By 2024, the COVID years are mostly out of the window and the trend guess improves (12.9% error for 2025).

**What this means for AI 2:** a model that simply learns trends will repeat this mistake. AI 2 needs the COVID flag
(already in the panel) and should be tested on whether it learns that the 2020–21 drop was temporary.

---

## 5. Where AI 2 can win (test years, cMAPE)

| Group | Rows (1 year) | N0, 1 year | N0, 2 years |
|---|---|---|---|
| 10–50 buses | 549 | 9.6% | 13.4% |
| 51–250 buses | 426 | 9.9% | 13.4% |
| more than 250 buses | 154 | **6.4%** | 9.5% |
| Diesel | 649 | 8.0% | 11.5% |
| CNG | 259 | 9.5% | 13.7% |
| Mixed fuels | 95 | 9.5% | 14.3% |
| Gasoline | 62 | 13.8% | 19.1% |
| **Electric (≥ 20% battery buses)** | 64 | **15.7%** | 16.1% |

- **Large agencies** are very stable from year to year, so "same as last year" is hard to beat there.
- **Electric and gasoline fleets** change the most, because their buses are being replaced. This is where knowing
  fleet age and fuel mix should help AI 2 most.
- **N1 and N2 are worse than N0 in every group**, so N0 is the bar everywhere.

---

## 6. MBTA worked example

![MBTA](figures/ai2_06_mbta_baselines.png)

| Target year | Actual CO₂ (t) | N0 | N0 error | N1 | N1 error |
|---|---|---|---|---|---|
| 2023 | 63,586 | 60,029 | −5.6% | 54,357 | −14.5% |
| 2024 | 62,543 | 63,586 | +1.7% | 57,878 | −7.5% |
| 2025 | 57,880 | 62,543 | +8.1% | 61,533 | +6.3% |

- **Before COVID**, MBTA CO₂ fell steadily (84.9 kt → 66.0 kt), so the trend guesses were better than N0 for
  2018–2020.
- **After 2021**, CO₂ went up and down, so N0 was better.
- **In 2025**, CO₂ fell 7.5% while service stayed the same (CO₂ per mile 2.84 → 2.58 kg). The MBTA's fleet went from
  55% to 56% hybrid with 12% new buses in 2024; this is the kind of change AI 2 should pick up.

---

## 7. What this means

| Finding | Meaning |
|---|---|
| N0 is the best simple guess at every horizon | **AI 2's bar: 8.78% at one year, 12.22% at two years** |
| Trend guesses are fooled by COVID | AI 2 must handle the 2020–21 years explicitly |
| N0 is weakest for changing fleets | AI 2's fleet features (age, fuel mix, new buses) are where it can win |
| Large agencies are very stable | Little room there; the gain will come from small and medium agencies |
| Baselines produce no range | The 80% range target (T3) applies only to the AI model |

---

## 8. Next: Phase 5.2, first AI 2 model

Train the two-part model (miles × CO₂ per mile), first with a regularised linear regression and then LightGBM, using
the **practice windows only** to choose features and settings. Then score it once on the test windows against the
bar above.
