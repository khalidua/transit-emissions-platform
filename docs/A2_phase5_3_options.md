# AI Pipeline 2 — After Phase 5.2: Can AI 2 still be made to work?

**Project:** Data-Driven Public Transportation Emissions Analytics and Decision Support Platform (24CSAI)
**Pipeline:** AI 2 — Emissions outlook
**Author:** Omar Hazem
**Date:** 21 Dec 2026
**Status:** Planning note. Nothing in this note has been run yet.
**Builds on:**
- `docs/A2_phase5_1.md` (baselines)
- `docs/A2_phase5_2.md` (models: no learned model beats "same as last year")

---

## 1. The question

Phase 5.2 showed that, under the frozen spec 1.0, no learned model beats "same as last year" (N0) when forecasting an
agency's total yearly bus CO₂:

| Horizon | N0 | Best AI 2 | Result |
|---|---|---|---|
| 1 year | 9.24% | 9.15% | −1.1%, not significant |
| 2 years | 12.86% | 14.96% | 16% worse |
| 3 years | 15.83% | 16.85% | 6% worse |

Is there a legitimate way to make AI 2 work, or is it impossible?

**Short answer:** beating N0 on the **same question with the same data** is very unlikely. AI 2 can become useful and
beat a fair baseline if we **change what it predicts** or **give it information about the future**. Any new version must
be tested on data it has not been tuned on.

---

## 2. Why the current set-up cannot really win

1. **Total CO₂ behaves almost like a random walk.** Next year is about this year plus a change that mostly cannot be
   seen in advance:
   - service cuts or expansions decided during the year
   - bus deliveries and retirements
   - fuel switches
   - reporting corrections

   A model that sees only the past cannot know these. For yearly business and energy series, "same as last year" is
   often close to the best possible forecast.
2. **Too few normal years.** Fuel-based CO₂ starts in 2015, and a scored forecast needs 3 years of history. Before
   the test, that leaves about two normal year-to-year transitions (targets 2018 and 2019), the COVID collapse
   (2020–2021) and the rebound (2022).
3. **Our own evidence.** The best of 64 configurations gained only 1.1% at one year. At two years the model
   extrapolated a decline that had stopped: it forecast −7% when CO₂ actually rose +3%.

**What we will not do:** keep trying ideas until one beats the 2023–2025 test. Those test years have been seen, so any
model tuned after seeing them would be fitted to the test. That would be p-hacking, and an examiner who knows
forecasting would see it.

---

## 3. Three legitimate ways forward

### Option 1 — Predict the predictable part: CO₂ per mile, given planned service (recommended)

**Idea.** Yearly bus CO₂ = revenue miles × CO₂ per mile.

| Part | What drives it | Predictable? |
|---|---|---|
| Revenue miles | Management decisions on service | Not by a model, but **the agency already knows its planned service** for next year |
| CO₂ per mile | Fleet age, retirements, fuel types, bus size | **Changes slowly**, driven by the fleet, which is partly visible in advance |

AI 2 would predict **CO₂ per mile** (`intensity_kg_vrm`). The platform multiplies it by the miles the planner enters:

> "If you run 10.2 million revenue miles next year, expected bus CO₂ is about X t (80% range Y–Z)."

**Why it is better:**
- It removes the part nobody can forecast (service decisions) and keeps the part a model can learn (fleet
  technology).
- It is **more useful for planners**. It answers "what will our CO₂ be under our planned service?", which fits the
  platform's purpose of comparing fleets on fixed service. Today's question, "what will happen anyway?", fits it less
  well.
- It links to the fleet scenarios in AI 1 and the R engine: the same planned service under a different fleet.

**Fair comparison.** The miles must be the same for every method, so the baselines change:

| Baseline | Forecast of CO₂ per mile at T + h |
|---|---|
| **I0** | Same as the origin year (persistence of intensity) |
| **I1** | Straight-line trend of intensity over the history window |
| **I2** | Fleet-average reference: intensity scaled by the expected change in average bus age (no learning) |

In the backtest, the **actual** revenue miles of the target year stand in for "planned miles". This assumes the
agency's plan is close to what it delivers. The assumption must be stated, and it can be tested by adding noise to the
miles.

**Main risk:** CO₂ per mile may also be close to a random walk. That is why the first step is a practice-only check
(section 5).

### Option 2 — Give the model information about the future

The 5.2 model only saw the past. Some forward-looking information is public and could be joined to the panel by agency
and year:

| Source | What it tells us in advance | Effort |
|---|---|---|
| **FTA Low or No Emission Vehicle Program awards** (annual lists of funded agencies and projects) | Electric or low-emission buses are funded; deliveries usually follow 1–3 years later | Medium: collect the award lists for 2015–2025 and match grantees to NTD IDs |
| **Fleet age from the NTD Revenue Vehicle Inventory** (already in `data/raw/`) | Share of buses at or near the FTA minimum useful life (12 years for a standard bus): replacements are likely soon | Low: the inventory is already processed in Phase 4.1 |
| FTA Bus and Bus Facilities grants | Funded replacements | Medium |

This targets exactly the agencies where N0 is weakest. Phase 5.1 found N0's error is 15.7% for fleets going electric,
against 9.2% overall, and Phase 5.2 hinted at a 7–11% gain there. That hint was found after the test, so it is only a
hypothesis.

Option 2 can be combined with Option 1: forward-looking fleet information is most useful for predicting CO₂ per mile.

### Option 3 — A longer history

More normal years would give the model more to learn from. Before 2015, NTD published energy consumption in its annual
data tables.

**Uncertain:** Phase 4.0 chose 2015–2025 for fuel, and we have not checked whether older tables use the same
definitions, units and agency IDs. This option needs a data audit first. If the older data are compatible, they would
add roughly 2002–2014 as practice years, which would help Options 1 and 2 as well.

---

## 4. How to test any of these fairly

1. **Write spec version 2.0 before running anything.** It fixes:
   - the target (total CO₂ or CO₂ per mile)
   - the candidates and their settings
   - the baselines (I0, I1, I2 for Option 1)
   - the scored rows and the success thresholds

   Freeze it with a fingerprint, as for spec 1.0.
2. **Develop only on the practice windows** (targets 2018–2022, non-COVID for selection).
3. **Test on data the model has never been tuned on.** In order of strength:

| Test | Strength | When |
|---|---|---|
| **Next NTD annual release** (target year 2026) | Strongest: the data did not exist during development | Probably late 2027; check the NTD release schedule. Likely after the project ends. |
| Agencies held out from development, on the practice years | Medium: new agencies, but years already used | Possible now |
| 2023–2025, re-used | **Weak**: these years have been seen (Phase 5.2) | Possible now. Must be labelled "after-the-fact" if reported at all. |

4. **Keep the spec 1.0 result as it is.** Phase 5.2's negative result stays in the report whatever spec 2.0 shows.

---

## 5. Proposed steps

| Step | What | Touches the test years? | Effort |
|---|---|---|---|
| 0 | Ask Dr. Ghalwash whether AI 1's wins plus an AI 2 research chapter (with the negative result) meet the DSAI requirement. The answer decides how much time AI 2 deserves. | No | Meeting |
| 1 | **Practice-only check of Option 1:** is CO₂ per mile more predictable than its own persistence (I0) on the 2018, 2019 and 2022 targets? Same models as 5.2, same rows. | **No** | About 1 day |
| 2 | If step 1 shows a clear practice gain (for example at least 5% vs I0): add the fleet-age features (Option 2, low effort) and write and freeze spec 2.0 | No | 1–2 days |
| 3 | Optional: collect the Low-No award lists and match them to NTD IDs (Option 2, medium effort) | No | 2–4 days |
| 4 | Score spec 2.0 on agencies held out from development, and later on the next NTD release | Only new data | — |
| 5 | Write the AI 2 research chapter. It covers the rolling-backtest design, cMAPE, the strong persistence baseline, the COVID break, the spec 1.0 negative result and spec 2.0 if done. | — | — |

**Stop rule:** if step 1 shows no clear gain on practice, stop developing AI 2 models. Report AI 2 as research and
spend the time on AI 1 and the platform.

---

## 6. Recommendation

1. **Do not let the grade depend on AI 2 beating N0.** AI 1 has measured wins
   (`docs/A1_phase2_1_can_ai1_beat_the_median.md`): −30.5% vs the timetable on routes without history, T5 met.
2. **AI 2 is already a valid research chapter.** A careful, pre-registered backtest showing that persistence is very
   hard to beat is a real finding. Aaron asked for exactly this ("report them as research").
3. **If time allows, try Option 1** (CO₂ per mile with planned miles), starting with the practice-only check in step 1.
   It is the most useful for planners and the most likely to beat a fair baseline.
4. **Never re-tune on 2023–2025.**
