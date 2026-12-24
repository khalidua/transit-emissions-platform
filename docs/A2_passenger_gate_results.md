# AI 2 Replacement, Idea 3: Go/No-Go Test of the Riders-per-Route Model

**Project:** Data-Driven Public Transportation Emissions Analytics and Decision Support Platform (24CSAI)
**Author:** Omar Hazem
**Date:** 23 Dec 2026
**Status:** Internal note
**Code:** `src/ai2/passenger_gate.py`, tests in `tests/test_ai2_passenger_gate.py`
**Rules agreed before the test:** `src/ai2/passenger_gate_spec.json`, recorded changes in `src/ai2/passenger_gate_amendment.json`
**Background:** `docs/A2_replacement_ideas.md`, `docs/A2_fuel_gate_results.md`

---

## 1. Result: NO-GO

| Agreed condition | Needed | Reached | |
|---|---|---|---|
| Average error compared with the best simple formula | at least 10% lower | **4.7% lower** | Fail |
| Whole 95% interval on the better side | below 0 | −12.0% to **+1.3%** | Fail |
| Cities where the model wins | at least 4 of 6 | 4 of 6 | Pass |

The model is slightly better on average, but the difference is too small and could be luck. By the agreed rule, we stop.

---

## 2. The question

To show CO₂ per passenger for each route, an agency needs riders per route. Many agencies do not publish them, but every
agency that reports to NTD gives its total bus riders. **Can a model trained on other cities split that total between the
routes better than a simple formula?**

---

## 3. Set-up

| City | Month | Routes | Riders matched to a timetable |
|---|---|---|---|
| Boston | October 2024 (autumn 2024 averages) | 149 | 100% |
| New York | November 2026 | 345 | 100.0% |
| Chicago | April 2025 | 122 | 99.9% |
| Pittsburgh | April 2025 | 95 | 100% |
| Everett WA | April 2024 | 10 | 100% |
| Central Maryland | April 2025 | 15 | 100% |

- **Test:** train on five cities, test on the sixth, for each city in turn.
- **Inputs, the same for the formula and the model:** service hours, trips, speed, route length, and the people, jobs and
  homes without a car within 400 m of the route's stops (US Census: ACS 2023 and LODES 2022).
- **Formula:** log-linear. The set of inputs was chosen inside the training cities.
- **Model:** LightGBM, average of 5 runs. Its settings were chosen inside the training cities.
- **Error:** sum of |predicted − counted| ÷ sum of counted riders, per city, then a plain average of the six.

---

## 4. Results (error in %)

| City | Share by service hours | **Best simple formula** | **ML model** | Better |
|---|---|---|---|---|
| Boston | 29.4 | **19.8** | 20.1 | Formula |
| New York | 36.3 | **34.6** | 35.3 | Formula |
| Chicago | 15.7 | 15.2 | **14.1** | ML |
| Pittsburgh | 36.6 | 24.4 | **22.5** | ML |
| Everett WA | 28.4 | 15.2 | **11.5** | ML |
| Central Maryland | 28.3 | 24.9 | **24.3** | ML |
| **Average** | **29.1** | **22.3** | **21.3** | ML, −4.7% |

---

## 5. What we learned

- **The simple formula is strong.** With only trips and speed added to service hours, it cuts the average error from
  29.1% to 22.3%.
- **People, jobs and car ownership near the stops did not help the formula.** It was never better with them inside the
  training cities. Agencies probably already run more buses where more people ride, so the timetable carries that
  information.
- **New York is hard for every method.** Without it, the model would be about 7% better than the formula, still below
  the 10% mark. (This was worked out after seeing the results, so it is for information only.)
- **The largest gain is in Everett, which has only 10 routes,** so it is weak evidence.

---

## 6. Changes and corrections

1. **New York's month changed** from April 2025 to November 2026, because the archive was too slow for the old
   timetables. This was recorded before any scoring.
2. **New York has zero riders city-wide on four weekdays** (9, 10, 11 and 27 November), which is missing data. Averages of
   complete days were used instead.
3. **The first run hung** because of a software conflict and produced no scores. It was fixed and run once.

---

## 7. Limits

- Only six cities, two of them very small.
- New York counts paid boardings, so people who do not pay are missing.
- The cities use different months and years.
- Route distances are straight lines between stops × 1.25.
- Passenger-km was not tested here. Only Boston publishes the number of people on board.

---

## 8. What to do with it

1. **Do not build this as the new AI 2.**
2. **CO₂ per passenger is still a good platform feature without AI:** use real counts where an agency has them, and the
   simple formula, clearly labelled as an estimate with about 22% error per route, where it does not.
3. **Two replacement ideas have now been tested fairly** and neither gives a clear gain over a simple formula. Together with the
   original forecast, this makes a solid research chapter.

---

## 9. Reproduce

```bash
python -m src.ai2.passenger_gate build
python -m src.ai2.passenger_gate test      # about 1 minute
```

Data is in `data/raw/passenger_gate/`, `data/raw/mbta_ridership/` and `data/raw/gtfs_archive/20241021.zip`.
