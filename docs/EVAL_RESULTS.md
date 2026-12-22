# Evaluation results — measured, deterministic

Command: `python3 eval/run_eval.py` (Python 3.12, stdlib only). Run three
times during development; output identical each time (all seeds fixed).
Data: synthetic/fictional with known ground truths. See METHODOLOGY.md.

```
dataset: SYNTHETIC (fictional), 364 days, seed=42, 12 injected anomalies
quality: ok=True n=364 missing=0 duplicates=0 gaps=0 mean=584.92
quality on corrupted copy: ok=False issues=['1 missing values', '1 negative values', '1 duplicate dates', '2 date gaps/irregular steps', '1 out-of-order dates']
decomposition: max_reconstruction_error=5.68e-14 residual_sd=27.1542 trend_slope=0.1924 (true 0.35)
seasonal indices (Mon..Sun): [-71.56, -46.86, -15.97, 4.71, 36.46, 78.23, 14.99]
decomposition on anomaly-free series: residual_sd=16.2380 (vs 27.1542 with injected anomalies)
trend slope without annual wave: 0.3498 (true 0.35); with annual wave the single-year slope is aliased, see docs
anomaly mad: flagged=12 tp=12 fp=0 fn=0 precision=1.0000 recall=1.0000 f1=1.0000
anomaly cusum: flagged=8 tp=8 fp=0 fn=4 precision=1.0000 recall=0.6667 f1=0.8000
anomaly mad_or_cusum: flagged=12 tp=12 fp=0 fn=0 precision=1.0000 recall=1.0000 f1=1.0000
anomaly mad seed=42: precision=1.0000 recall=1.0000
anomaly mad seed=1: precision=1.0000 recall=0.9167
anomaly mad seed=2: precision=0.9231 recall=1.0000
anomaly mad seed=3: precision=1.0000 recall=1.0000
mean daily demand=584.92 bootstrap 95% CI [578.63, 590.90] (note: iid bootstrap understates uncertainty under autocorrelation/seasonality)
did: estimate=11.4598 true=12.0 error=-0.5402 se=1.1321 t=10.123 ci95_normal=[9.2409, 13.6786]
did bootstrap 95% CI: [9.1707, 13.5691]
did placebo timing (true 0): estimate=-0.7116 se=2.0148
did permutation placebo: p=0.0010 n_perm=1000
did seed=1: estimate=8.0013 error=-3.9987
did seed=2: estimate=11.0445 error=-0.9555
did seed=3: estimate=11.2012 error=-0.7988
did seed=4: estimate=13.2111 error=+1.2111
did seed=5: estimate=11.3958 error=-0.6042
did null effect: estimate=-0.5402 (true 0) se=1.1321
```

## Reading these numbers
- MAD detection is near-perfect because injected anomalies (85–140 units)
  are large relative to residual noise; cross-seed results show the honest
  range, and smaller real anomalies would score worse.
- CUSUM recall 0.667 on spikes is expected: it accumulates persistent
  shifts. The union adds nothing here beyond MAD.
- DiD recovers 11.46 vs true 12.0 with placebos behaving (timing ≈ 0,
  permutation p=0.001, null ≈ 0). Seed 1's estimate of 8.00 is kept in the
  report: with 40 stores the estimator's sampling spread is real.
- Tests: 18 unittest tests, all passing.
