# transit-emissions-platform
A web-based transportation analytics and decision-support platform for estimating public transit emissions using GTFS data, comparing fleet scenarios, and supporting sustainable mobility planning.

## AI 2 — Emissions outlook (agency-year bus CO₂)

Data: National Transit Database (Fuel and Energy 2015–2025, Revenue Vehicle Inventory, TS2.1 service data) in
`data/raw/` (never edited).

```bash
python -m src.ntd.io        # Phase 4.0: harmonised NTD tables -> data/interim/ntd/*.parquet
python -m src.ntd.panel     # Phase 4.1: agency-year panel     -> data/interim/ai2_phase4_1/
python -m src.ai2.eval_spec  # Phase 5.0: frozen success criteria -> src/ai2/eval_spec.json
python -m src.ai2.baselines  # Phase 5.1: baselines N0/N1/N2     -> data/interim/ai2_phase5_1/
python -m pytest tests/
```

The panel has one row per bus agency (modes MB + RB) per year. Each row holds:
- tailpipe CO₂ from reported fuel × EPA factors
- revenue miles and CO₂ per revenue mile
- fleet age and fuel mix
- commuter-bus columns
- cleaning flags (`usable`, `exclusion_reasons`) and series breaks for mergers

Reports: `docs/A2_phase4_0.md` (data inventory, GO), `docs/A2_phase4_1.md` (panel),
`docs/A2_phase5_0_success_criteria.md` (frozen targets), `docs/A2_phase5_1.md` (baselines) and
`docs/A2_phase5_2.md` to `docs/A2_phase5_3_step2.md` (models). No model was reliably better than "same as last year":
`docs/A2_research_chapter.md`.

### Replacement ideas

`docs/A2_replacement_ideas.md` lists the candidates. Two were tested against a mark agreed beforehand, and neither is
recommended:

| Idea | Code | Report |
|---|---|---|
| Bus fuel model | `src/ai2/fuel_gate.py` | `docs/A2_fuel_gate_results.md`: passes, but a simple formula does equally well |
| Riders per route | `src/ai2/passenger_gate.py` | `docs/A2_passenger_gate_results.md`: no-go |
