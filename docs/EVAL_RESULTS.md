# Evaluation results — measured, deterministic

Command: `python3 eval/run_eval.py` (Python 3.12, stdlib only). Run three
times; output byte-identical each time (all seeds fixed). Test suite
(38 tests) also run three times, all passing, identical apart from the
reported wall-clock duration. Data: synthetic/fictional with known ground
truths. See METHODOLOGY.md.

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
ml forecasting: expanding walk-forward (7 folds, min_train=182, fold=28d), one-step-ahead, fit<calibration<test in every fold, 90% split-conformal intervals; hyperparameters fixed, not tuned on these folds
forecast seasonal_naive: n=182 mae=28.9978 rmse=41.7715 smape=0.0497 r2=0.5153 coverage90=0.9121 mean_width=151.81
forecast seasonal_naive residual drift: first_half_mae=29.85 second_half_mae=28.15 mean_shift=+0.145 pooled SD ks_halves=0.1319 window_mae=[24.6, 36.8, 28.7, 32.1, 33.4, 24.2]
forecast ridge: n=182 mae=23.4673 rmse=33.4213 smape=0.0399 r2=0.6897 coverage90=0.9121 mean_width=113.02
forecast ridge residual drift: first_half_mae=27.44 second_half_mae=19.49 mean_shift=+0.315 pooled SD ks_halves=0.2857 window_mae=[34.1, 30.9, 19.5, 24.8, 21.0, 17.7]
forecast gbstumps: n=182 mae=21.8923 rmse=32.6039 smape=0.0372 r2=0.7047 coverage90=0.9341 mean_width=106.01
forecast gbstumps residual drift: first_half_mae=23.18 second_half_mae=20.60 mean_shift=+0.253 pooled SD ks_halves=0.2527 window_mae=[20.7, 29.6, 19.8, 25.3, 22.6, 19.6]
forecast ridge final artifact: calibration n=67 mae=17.6637 rmse=25.1875 conformal_half_width=33.82
forecast ridge permutation importance (calibration, RMSE increase): roll_mean_28_minus_anchor=5.75, roll_mean_7_minus_anchor=4.89, dow_5=4.13, lag_3_minus_anchor=3.99, dow_0=3.29
forecast gbstumps final artifact: calibration n=67 mae=18.2858 rmse=26.0935 conformal_half_width=34.25
forecast gbstumps permutation importance (calibration, RMSE increase): roll_mean_7_minus_28=1.08, roll_std_7=0.83, lag_21_minus_anchor=0.13, roll_mean_28_minus_anchor=0.09, lag_3_minus_anchor=0.05
forecast seed=1: seasonal_naive_mae=29.51/rmse=44.96/cov=0.912 ridge_mae=23.63/rmse=35.46/cov=0.901 gbstumps_mae=22.56/rmse=33.95/cov=0.940
forecast seed=2: seasonal_naive_mae=25.30/rmse=37.34/cov=0.907 ridge_mae=20.10/rmse=28.99/cov=0.923 gbstumps_mae=20.19/rmse=29.15/cov=0.901
forecast seed=3: seasonal_naive_mae=23.49/rmse=33.04/cov=0.918 ridge_mae=22.57/rmse=31.29/cov=0.951 gbstumps_mae=19.08/rmse=27.73/cov=0.934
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
- ML forecasting (seed 42, walk-forward one-step-ahead): both models beat
  seasonal-naive clearly (MAE 23.47 ridge / 21.89 stumps vs 29.00 naive;
  RMSE 33.42 / 32.60 vs 41.77), and 90% split-conformal intervals cover
  91.2% / 93.4% at narrower widths than naive's (113.0 / 106.0 vs 151.8).
  Seeds 1–3 agree in direction every time. This validates the pipeline on
  synthetic structure; it is not evidence about any real store, and the
  anchoring design choice was informed by seed-42 walk-forward results
  (hyperparameters were not tuned on the folds).
- Residual drift: early folds are worse (ridge first-half MAE 27.44 vs
  second-half 19.49; KS between halves 0.286) — less training data and an
  annual phase the early folds have not seen. Coverage held near nominal
  despite that, on this synthetic series.
- Permutation importance: ridge leans on trailing rolling-mean deviation
  from the anchor plus Saturday/Monday indicators. For stumps no single
  feature permutation costs more than +1.08 RMSE — the feature set is
  largely redundant, which is stated rather than dressed up as insight.
- Tests: 38 unittest tests, all passing.
