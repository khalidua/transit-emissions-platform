# AI 2 Replacement: Three Candidate Ideas

**Project:** Data-Driven Public Transportation Emissions Analytics and Decision Support Platform (24CSAI)
**Author:** Omar Hazem
**Date:** 23 Dec 2026
**Status:** Internal note, written before the go/no-go test.
**Update, 23 Dec 2026:** idea 1 was tested. It passed the agreed mark, but a simple formula does equally well, so it is
not recommended as the new AI 2. See `docs/A2_fuel_gate_results.md`.
**Related:** `docs/A2_research_chapter.md` (why the original AI 2 stopped), `docs/new_ideas/AI_models_to_add_on.md` (wider ideas list)

---

## 1. Summary

The original AI 2, a yearly CO₂ forecast per agency, could not beat "same as last year" and is kept as a research
chapter. These three ideas could replace it:

| Rank | Idea | Question it answers | Is it really AI? | Data | Verdict |
|---|---|---|---|---|---|
| 1 | **Real-world fuel consumption** | How much fuel will this trip burn in real conditions? | Yes | Public, but only 3 diesel buses in one city | **Test first (go/no-go)** |
| 2 | **Intelligent fleet allocation** | Which of my buses should run on which routes? | No, it is optimisation | Mostly available | Build later as a platform feature |
| 3 | **Passenger-adjusted emissions** | Which routes are cleanest per passenger? | Only where passengers are not counted | Public for MBTA and New York | Backup if idea 1 fails |

**Recommendation:** run a strict go/no-go test on idea 1. If it passes, it becomes the new AI 2. If it fails, consider
idea 3. Idea 2 is valuable to planners either way, but it should not be the graded AI component on its own.

---

## 2. What a replacement must do

These lessons come from the original AI 2:
1. **Beat a simple method.** The simple method is chosen before testing, and so is the pass mark.
2. **Help the main workflow:** upload a timetable, choose a fleet, see emissions, compare scenarios.
3. **Use only what a planner knows** when they run the analysis.
4. **Be tested on unseen data:** other days, vehicles, routes or cities.

---

## 3. Idea 1: Real-world fuel consumption

### 3.1 The problem
gtfs2emis estimates emissions from distance, average speed and bus type. Two trips with the same bus, distance and
average speed get the same result, even if one climbs hills and idles in traffic. Real fuel use would differ.

### 3.2 What it would do
A model learns from recorded bus fuel use, then predicts the fuel for each part of a route. Fuel converts directly to
CO₂ (10.21 kg per US gallon of diesel).

| Input | Source |
|---|---|
| Distance | GTFS |
| Travel time | AI 1, or the timetable |
| Climb and descent | Elevation data |
| Road type | OpenStreetMap |

**Suggested form: a correction, not a total.** The model predicts how much more or less fuel a trip burns than its
average speed suggests, and that factor multiplies the gtfs2emis result. gtfs2emis keeps handling bus type and age,
which this data cannot teach (Section 3.5).

**How it fits:** AI 1 predicts how long a trip takes, and AI 2 uses that time to predict how much fuel it burns.

### 3.3 The data
The HD-EMMA project (Vanderbilt University, University of Houston, University of South Carolina and the Chattanooga
transit agency, CARTA) publishes:

| File | Content | Status |
|---|---|---|
| Cleaned diesel samples | 54,741 stretches of road, 14,734 km, 735 hours, 1,985 gallons | Downloaded and tested |
| Raw logs of 3 diesel buses | Time, GPS, fuel used and fuel level, 22 Aug – 16 Oct 2019 | Only the start of 2 files inspected |
| Raw logs of 3 electric buses | Same period | Not inspected |

The raw fuel reading is a running counter with steps of 0.001 gallon. Millions of rows are repeated readings of that
counter, not millions of independent examples.

### 3.4 First look: is there a signal?
The cleaned diesel samples were split into 10 consecutive parts. Each part was predicted by models trained on the other
nine. Errors are for stretches of 50 samples, about 12.6 km.

| Method | Error | Compared with the speed curve |
|---|---|---|
| Fixed fuel per km | 17.1% | 34% worse |
| **Speed curve** (16 speed bins, similar in idea to gtfs2emis) | **12.7%** | — |
| ML: distance + time | 11.1% | 13% better |
| ML: + hills | 11.0% | 14% better |
| **ML: + hills + road type** | **10.8%** | **15% better** (95% interval: 12% to 18%) |
| ML: + hills + road type + weather | 11.0% | 14% better |

**What this shows:**
- There is a real signal. The gain is larger than anything the original AI 2 achieved.
- **Most of the gain comes from distance and time**, not from hills. This makes AI 1's travel times important.
- **Hills matter for single stretches, not whole routes.** For single stretches, adding hills cuts the error from 25.9%
  to 20.6%. Over about 12 km, climbs and descents mostly cancel out. So hills would improve the emissions map more than
  the route totals.
- Weather did not help.

**What this does not show:**
- The file has no bus ID and no date, so **unseen buses and unseen days are not tested**.
- The model used the **actual** driving time. A planner only has a predicted time, so the real gain will be smaller.
- The speed curve was fitted to these buses. It is not gtfs2emis itself.

Reproduce with `python -m src.ai2.fuel_quick_check` (results in `data/interim/ai2_replacement/`).

### 3.5 Risks

| Risk | Why it matters | Response |
|---|---|---|
| Only 3 diesel buses, all the same 2014 model | It cannot learn differences between bus types or ages | Predict a correction only, and leave bus type to gtfs2emis |
| One city, late summer and autumn | It may not work in Boston or in winter | State the limit; look for a second dataset |
| No licence found on the project's repository | We may not be allowed to reuse the data | Ask the authors before relying on it |
| Part of the stop effect is already in the average speed | Risk of counting it twice | Always compare with the speed curve |
| No other pollutants | Fuel gives CO₂, not NOx or PM | Correct CO₂ only |

### 3.6 Go/no-go test
**Proposed pass mark, to be agreed before the test runs:** at least 10% lower error than the speed curve, with the whole
95% interval on the better side, in **both** tests:
1. days the model never saw;
2. a bus the model never saw.

The test uses the raw logs and only inputs a planner would have, so the actual driving time is not allowed.

---

## 4. Idea 2: Intelligent fleet allocation

### 4.1 The problem
The platform answers "what happens if I change my fleet?" It does not answer "how should I use the buses I already
have?" gtfs2emis applies one average fleet to the whole service.

### 4.2 What it would do
The planner enters the buses they own, for example 40 older diesel, 30 newer diesel and 20 CNG. The platform suggests
how many of each type to run on each route so that total CO₂ is lowest, without using more buses than exist.

**How it would work:**
1. Run gtfs2emis once per bus type to get the emissions of each type on each route.
2. An optimiser (integer programming) finds the best assignment.
3. Check the chosen plan with a full gtfs2emis run.

### 4.3 Evidence that it works
The HD-EMMA team did this for Chattanooga, including electric buses. They report possible savings of **$145,635 in
energy cost and 576.7 tonnes of CO₂ per year**.

### 4.4 Honest assessment
- **It is not machine learning.** An optimiser solves it, so it is weak as the graded AI component.
- **The saving depends on bus types reacting differently to routes.** If a new bus saves the same share on every km of
  every route, then moving it between routes only helps when it drives more km there.
- **Idea 1 does not supply that difference yet**, because its data covers one diesel model. The differences would have to
  come from gtfs2emis.
- **We don't know today's assignments.** Agencies rarely publish which bus runs where, so the comparison would be with
  "every route gets the average fleet".
- Real limits such as depots, bus length and shared vehicle blocks must be included, or the plan cannot be used.

**How to test it:** compare the optimiser with trying every option on small cases, and compare its plan with the
average-fleet assignment on MBTA.

**Relation to earlier ideas:** the fleet transition planner (A3 in `docs/new_ideas/AI_models_to_add_on.md`) decides which buses to
**buy**. This idea decides where to **use** them. Both could share the same optimiser.

---

## 5. Idea 3: Passenger-adjusted emissions

### 5.1 The problem
Total CO₂ can mislead. Example with made-up numbers:

| | Route A | Route B |
|---|---|---|
| Total CO₂ | 500 kg | 300 kg |
| Passenger-km | 10,000 | 2,000 |
| **CO₂ per passenger-km** | **50 g** | **150 g** |

Route A emits more in total, but it is three times cleaner per passenger-km.

### 5.2 What it would do
Show CO₂ per passenger-km for each route and hour, plus a map. Where an agency does not count passengers, a model
estimates them from the timetable and the area around the stops.

### 5.3 The data

| Dataset | Content | Status |
|---|---|---|
| MBTA bus ridership by trip, season, route and stop | Average boardings, alightings and **load on the bus** per trip and stop, each autumn 2016–2025; public domain (CC0) | Description read, file not downloaded |
| New York MTA bus ridership | Hourly riders per route from 2020, riders per stop from 2024 | Listed, not inspected |
| US Census (LODES, ACS) | Jobs, population and car ownership near stops | Not inspected |

### 5.4 Honest assessment
- **With passenger counts, no AI is needed.** For MBTA, load × distance between stops gives passenger-km directly. This
  could be a useful feature that is simple to add.
- **AI is only needed for agencies without counts.** The model would have to work in cities it never saw, but its
  route-level training data comes from two large ones.
- It moves the project from emissions towards ridership forecasting.

**Simple method to beat:** passengers per service hour, by route type.
**How to test it:** hide whole routes first, then train on one city and test on the other.

---

## 6. Side-by-side comparison

| | 1. Fuel consumption | 2. Fleet allocation | 3. Passenger-adjusted |
|---|---|---|---|
| Value to planners | High | **Very high** | High |
| Counts as machine learning | **Yes** | No | Partly |
| Works together with AI 1 | **Yes, directly** | Indirectly | No |
| Data | Small and narrow | Mostly available | Good for two cities |
| Clear simple method to beat | Speed curve | Average fleet | Passengers per service hour |
| Tested so far | First look: 15% better | No | No |
| Biggest risk | Does not transfer to other buses and cities | Small savings if bus types react alike | Does not transfer to small agencies |

These ratings are judgements, except the test result.

---

## 7. Decision and next steps

1. **Agree the pass mark** in Section 3.6 before running the test.
2. **Ask the HD-EMMA authors** for permission to use the data.
3. **Run the go/no-go test** for idea 1 on the raw logs.
4. **If it passes:** make it the new AI 2 and update the SRS. **If it fails:** stop, record it, and consider idea 3.
5. **Ask Dr. Ghalwash** whether the chosen idea meets the requirement for a second AI component.
6. Keep fleet allocation on the feature list for after the core platform works.

The SRS should not change until step 3 is done.

---

## Sources

- HD-EMMA project and datasets: https://smarttransit.ai/energy.html
- Ayman et al., *Data-Driven Prediction of Route-Level Energy Use for Mixed-Vehicle Transit Fleets*: https://arxiv.org/abs/2004.06043
- *Minimizing Energy Use of Mixed-Fleet Public Transit for Fixed-Route Service* (savings in Section 4.3): https://arxiv.org/abs/2004.05146
- MBTA Bus Ridership by Trip, Season, Route, Line, and Stop: https://www.arcgis.com/home/item.html?id=8daf4a33925a4df59183f860826d29ee
- MTA Bus Hourly Ridership 2020–2024: https://catalog.data.gov/dataset/mta-bus-hourly-ridership-2020-2024
- MTA Bus Stop Level Ridership: https://catalog.data.gov/dataset/mta-bus-stop-level-ridership-beginning-2024
