# AI 3 Results: How Close Is gtfs2emis to Reported Fuel?

**Project:** Data-Driven Public Transportation Emissions Analytics and Decision Support Platform (24CSAI)
**Author:** Omar Hazem
**Date:** 24 Dec 2026
**Status:** Internal note
**Code:** `src/ai3/pilot.py`, `src/ai3/scale.py`, tests in `tests/test_ai3_pilot.py` and `tests/test_ai3_scale.py`
**Rules agreed before the test:** `src/ai3/scale_spec.json` (pilot: `src/ai3/pilot_spec.json`, recorded change in `src/ai3/pilot_amendment.json`)

---

## 1. Result: a simple correction, no ML

- **Diesel:** reported CO₂ is on average **1.33 times** the gtfs2emis estimate. Multiplying by this number cuts the
  average error from **24.0% to 12.3%**.
- **Natural gas (CNG):** the estimate is already about right on average (1.03 times). A correction does not help.
- **ML:** a small model was not better than one correction per fuel type, so by the agreed rule we do not build one.

---

## 2. The question

gtfs2emis calculates bus CO₂ from the timetable. US agencies also report the fuel they used to the National Transit
Database (NTD), and fuel converts directly to CO₂. **How far apart are the two numbers, and can the gap be corrected?**

Reported fuel and reported miles are never inputs to a correction. Reported fuel is only the answer we compare with.

---

## 3. Set-up

- Yearly CO₂ per agency, fiscal year 2025, for fleets that are at least 95% diesel or at least 95% CNG.
- Every bus trip in the timetable goes through gtfs2emis and is counted for the days it runs in the fiscal year.
- 51 agencies met the rules and 45 ran. The **main set is the 37** whose reported miles are within 15% of the timetable
  (23 diesel, 14 CNG).
- Each agency is scored with a correction calculated from the other agencies only.

Six agencies were left out:

| Agency | Reason |
|---|---|
| Yakima | 5% of trips lost (limit 2%) |
| Metro-North | Timetable has no ordinary Monday |
| Fairfax CUE | Service given as headways, not trips |
| Gainesville | Timetable covers no day of the fiscal year |
| Dallas DART | Timetable covers only 14 days (28 needed) |
| El Paso | gtfs2emis stopped with an error on the file |

---

## 4. Results

Average error against reported CO₂, main set:

| Method | All 37 | Diesel (23) | CNG (14) |
|---|---|---|---|
| gtfs2emis alone | 20.9% | 24.0% | 15.9% |
| One correction for everyone | 17.2% | 11.5% | 26.7% |
| **One correction per fuel type** | **14.1%** | **12.3%** | **17.2%** |
| Small model (speed, bus age and length, fleet size, weather) | 15.2% | 12.9% | 19.1% |

| Comparison | Change in error | 95% interval |
|---|---|---|
| Correction per fuel type vs gtfs2emis alone | −32.5% | −48.4% to −15.9% |
| Small model vs correction per fuel type | +7.8% | −8.7% to +29.7% |

The model needed at least 10% lower error with the whole interval below 0.

**Why diesel is too low.** Reported CO₂ was above gtfs2emis for all 23 diesel agencies. The 1.33 splits into:

- 1.12 for empty driving, such as trips to and from the garage, which are not in the timetable
- 1.21 for more CO₂ per mile than gtfs2emis assumes
- 0.98 for the difference between timetable miles and reported miles in service

---

## 5. Limits

- **The timetable must match the real service.** On all 45 agencies the gain from the correction is only 12.0%, with an
  interval from −29.4% to +4.9%, so it is not clear there.
- **The reported number is noisy.** Reported CO₂ per mile changes by 10.5% a year on average, so part of the remaining
  error may not be fixable.
- **CNG gallons.** We have not confirmed which gallon unit NTD uses for CNG. If it is the diesel equivalent, the CNG gap
  is about 1.16, not 1.03.
- **Small sample.** 37 agencies cannot rule out a small gain from ML with these inputs.
- **Scope.** US only, yearly CO₂ only. NOx and PM cannot be checked this way. Hybrid, electric and mixed fleets were not
  tested.

---

## 6. Recommendation

1. Stop the ML part of AI 3.
2. Keep it as a validation feature: for US diesel fleets, show the gtfs2emis estimate, the corrected yearly CO₂, and the
   measured accuracy (about 12% average error when the timetable matches the service).
3. Do not count it as an AI component. It is one multiplication.

What AI 3 becomes in the platform is still a team decision.
