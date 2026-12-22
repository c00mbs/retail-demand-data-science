# Evaluation
`python3 eval/run_eval.py` — deterministic (seeded synthetic data and
resampling). Ground truths (injected anomalies, true DiD effect) are known by
construction. The ML forecasting section reports expanding walk-forward
one-step-ahead results for seasonal-naive vs ridge vs gradient-boosted
stumps, split-conformal coverage/width, residual drift, permutation
importance, and cross-seed (1–3) checks. Protocol and measured numbers:
`docs/EVAL_RESULTS.md` and `docs/METHODOLOGY.md`.
Data is fictional/synthetic; nothing here measures real stores.
