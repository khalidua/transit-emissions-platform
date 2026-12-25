"""AI 1 Phase 2.2: full network test, average-time models and effect on CO2.

Report: docs/A1_phase2_2_full_network_and_co2.md. Rules, written before each test: plans/. Outputs (local):
data/interim/ai1_phase2_2/ (or the folder in the environment variable AI1_PHASE2_2_OUT).

    python -m src.ai1.phase2_2.prep [ROUTE ...]          # lagged features and rolling medians, one route at a time
    python -m src.ai1.phase2_2.matrix                    # training and validation samples as .npy files
    python -m src.ai1.phase2_2.train 0 7 30 90 180       # typical-time models, choice on validation
    python -m src.ai1.phase2_2.freeze                    # locks the choices; refuses to run twice
    python -m src.ai1.phase2_2.score 0 1 --validation-check   # must reproduce the validation numbers
    python -m src.ai1.phase2_2.score 0 1                 # the 2025 test
    python -m src.ai1.phase2_2.report
    python -m src.ai1.phase2_2.average_time train 0 90   # models that predict the average time (2024 data only)
    python -m src.ai1.phase2_2.average_time history
    python -m src.ai1.phase2_2.average_time no-history
    python -m src.ai1.phase2_2.co2 fleet && Rscript src/ai1/phase2_2/co2_factors.R && python -m src.ai1.phase2_2.co2 test

`score SHARD N` splits the routes over N processes. Peak memory is about 3 GB per step.
"""
