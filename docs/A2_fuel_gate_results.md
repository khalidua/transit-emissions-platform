# AI 2 Replacement, Idea 1: Go/No-Go Test of the Fuel Model

**Project:** Data-Driven Public Transportation Emissions Analytics and Decision Support Platform (24CSAI)
**Author:** Omar Hazem
**Date:** 23 Dec 2026
**Status:** Internal note
**Code:** `src/ai2/fuel_gate.py`, tests in `tests/test_ai2_fuel_gate.py`
**Rules agreed before the test:** `src/ai2/fuel_gate_spec.json`, one recorded change in `src/ai2/fuel_gate_amendment.json`
**Background:** `docs/A2_replacement_ideas.md`

---

## 1. Result

- **The model passes the agreed mark.** It needed at least 10% lower error than the speed curve. It reached **19.2%** on
  unseen days and **18.4%** on an unseen bus.
- **But a simple formula does equally well.** Distance, time and hills, times one factor per hour of day, ties the model
  in both tests and clearly beats it in areas neither has seen.
- **Recommendation: do not adopt the ML model as the new AI 2 on this evidence.** The agreed comparison was too easy,
  because the speed curve did not know the hour of day and the model did.

---

## 2. Set-up

| Item | Value |
|---|---|
| Data | Buses 149 and 150 (Chattanooga, Aug – Oct 2019): 14,652 km, 524 hours, 1,730 gallons, 75 bus-days |
| Row | One crossing of a 200 m map cell in one heading (109,786 rows) |
| Score | Total error over stretches of about 12 km (1,267 stretches) |
| Left out | Stops of 3 minutes or more, and gaps in the GPS or fuel record |
| Expected time | Median pace at the same place on **other** days (or the other bus), never the scored trip's own time |
| Model | LightGBM that predicts a correction to the speed curve |
| Interval | 95% bootstrap over bus-days |

**Recorded change:** bus 148 has 1.46 million GPS rows but no fuel readings. "Train on two buses, test on the third" became
"train on one, test on the other, both ways". This was written down before anything was scored.

---

## 3. Results

Error in %, and change compared with the speed curve. Only the first two tests count for the pass mark.

| Method | Unseen days | Unseen bus | Unseen area (extra) |
|---|---|---|---|
| Fixed fuel per km | 16.1 | 15.7 | 16.4 |
| **Speed curve (agreed baseline)** | 14.5 | 14.0 | 14.3 |
| **ML correction** | **11.7 (−19.2%)** | **11.4 (−18.4%)** | 12.8 (−10.3%) |
| Speed curve × hour factor | 12.3 (−14.9%) | 12.1 (−13.3%) | 12.1 (−15.0%) |
| **Simple formula × hour factor** | **11.9 (−17.8%)** | **11.6 (−17.2%)** | **11.4 (−19.8%)** |

95% intervals of the ML correction against the speed curve: [−22.7, −15.7] and [−22.5, −14.3].

**ML against the simple formula × hour factor:**

| Test | ML compared with the formula | Meaning |
|---|---|---|
| Unseen days | −1.7% [−3.8, +0.2] | Tie |
| Unseen bus | −1.5% [−4.5, +1.2] | Tie |
| Unseen area | **+11.9% [+7.7, +16.1]** | ML is worse |

The simple formula: fuel = a × distance + b × expected time + c × climb + d × descent, times one factor per hour (separate
for weekdays and weekends).

---

## 4. Where the gain comes from

| ML model without… | Unseen days, gain over the speed curve |
|---|---|
| nothing removed | −19.2% |
| hills | −15.6% |
| road type | −19.8% |
| distance | −18.1% |
| **hour and weekend** | **−3.0%** |

- **Hour of day is almost the whole story.** These buses used about 39 L/100 km at 5 am and about 53 at noon.
- Likely reasons are air-conditioning in the midday heat, traffic and passenger load. The data cannot separate them.
- Hills help a little. Road type does not help.

---

## 5. Corrections made during the test

1. **An input that was not agreed.** The first run also gave the model the number of past trips at each place, which can
   act as a hidden location label. It scored −24.8% and −21.8%. That run is void; it is kept in
   `data/interim/ai2_replacement/run1_with_extra_input/`. All numbers above are without it.
2. **The baseline was too weak.** The hour-factor comparison was added **after** seeing the pass, so it is not part of the
   agreed mark. It is reported because it changes the conclusion.

---

## 6. Limits

- Two buses of the same model, one city, late summer and autumn.
- The hour pattern may be different in winter or in another city.
- The unseen-area test still uses known travel times for the new area.
- No licence was found for the data. Ask the authors before publishing anything built on it.
- These logs have now been used. More tuning on them would not be a fair test.

---

## 7. Options

1. **Look at idea 3 (passenger-adjusted emissions)** for the AI 2 role. Fix the strongest simple method first.
2. **Keep the simple formula as a small platform feature,** an hour-of-day fuel adjustment, if the licence allows it and
   a second dataset confirms the pattern.
3. **Ask Dr. Ghalwash** whether AI 1 plus the AI 2 research work already meet the requirement.

---

## 8. Reproduce

```bash
python -m src.ai2.fuel_gate build
python -m src.ai2.fuel_gate test unseen_days   # also unseen_bus, unseen_area
python -m src.ai2.fuel_gate verdict
```

The raw logs, elevation tiles and OpenStreetMap roads must be in `data/raw/hdemma_carta/` and `data/raw/elevation/`.
