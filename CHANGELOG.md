# Changelog

## 0.2.0 — 2026-12-22
- ML demand-forecasting pipeline, from scratch, stdlib only: leakage-safe
  lag/rolling/calendar features with same-weekday median anchoring; ridge
  regression and gradient-boosted decision stumps; seasonal-naive baseline;
  expanding walk-forward evaluation (fit < calibration < test);
  split-conformal prediction intervals with measured coverage; permutation
  and intrinsic feature importance; residual-drift diagnostics (halves,
  KS, window MAE); JSON model artifacts (no pickle) with train/evaluate/
  predict CLI and recursive multi-step inference. Integrated into the demo
  CLI, eval harness (incl. cross-seed checks), tests (38 total), README,
  methodology, and measured-results docs. All data remains synthetic and
  labelled as such.

## 0.1.0 — 2026-12-22
- Initial release: from-scratch stdlib-only implementation, seeded synthetic
  data, deterministic evaluation harness, unit tests, methodology and
  measured-results docs.
