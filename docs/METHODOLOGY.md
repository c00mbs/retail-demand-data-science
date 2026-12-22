# Methodology

## Generating processes (synthetic)
Daily demand (364 days): 520 + 0.35/day trend + weekly seasonal offsets
(Saturday peak) + annual sine wave (amplitude 28) + N(0,17) noise; 12
anomalies of ±85–140 units injected at recorded indices away from the edges.
DiD panel: 40 stores × 16 weeks, store fixed effects, common trend/seasonal,
N(0,9) noise, +12.0 units/week for 20 treated stores from week 8. Parallel
trends holds by construction — in real data that assumption is the whole
argument, and it is untestable in the post period.

## Decomposition
Additive, period 7. Trend = centred moving average (2xMA for even periods).
Seasonal index per weekday = mean detrended value, normalised to sum to
zero. Residual = remainder. Trend/residual undefined (None) within half a
period of the edges. Reconstruction is exact by algebra where defined, so
the informative diagnostics are residual SD and recovered seasonal pattern /
slope — not reconstruction error alone, which is reported for completeness.
Known aliasing: with one year of data, the annual wave partially loads onto
a linear trend-slope fit (0.1924 vs true 0.35); removing the wave recovers
0.3498. Multi-year data or explicit annual terms are the real fix.

## Anomaly detection
Modified z = 0.6745(x - median)/MAD on residuals, flag |z| > 3.5
(Iglewicz–Hoaglin). CUSUM: two-sided, k=0.5, h=5 on robustly standardised
residuals, resetting the alarming side. Scored against injected indices
(precision/recall/F1), across multiple seeds for the MAD detector.

## Difference-in-differences
Unit-level: each store's post-minus-pre mean change; estimate = treated mean
change − control mean change. SE from the two samples of store-level changes
(Welch form). Bootstrap resamples stores. Placebo timing moves the cutoff to
mid-pre-period (true effect 0). Permutation placebo shuffles treatment
labels across stores 1,000 times; p = (extreme+1)/(n+1).

## Data quality
Checks: missing, non-finite/non-numeric, negative, duplicate dates, date
gaps/irregular steps, out-of-order dates, longest identical-value run
(stuck-feed smell). Reports indices and issues; fixes nothing silently.

## ML forecasting
Features (24) for target day t use only values before t plus t's calendar:
lags 1/2/3/7/14/21/28, trailing 7/28-day rolling mean and SD, lag and
rolling-mean differences, same-weekday spread, weekday one-hot, weekend flag,
and day-of-year sin/cos. Models predict the deviation from an anchor — the
median of the same weekday over the previous four weeks — and level features
are expressed relative to the anchor. This anchoring was adopted after an
absolute-level version failed walk-forward evaluation during development
(ridge RMSE ≈42.9 vs seasonal-naive 41.8, with large late-period bias):
with a single year of trend + annual seasonality, absolute lag/rolling
levels are collinear with calendar terms, the fit does not anchor on recent
values, and it breaks as the annual phase leaves the training range. The
median anchor is also robust to one anomalous week, unlike lag-7 alone.

Models, all from scratch: ridge regression (standardised features, scaler
fit on training rows only, normal equations via Gaussian elimination with
partial pivoting, alpha=10, unpenalised intercept = training mean);
gradient-boosted decision stumps (squared loss, exhaustive search over every
feature and midpoint threshold with cumulative-sum SSE scans, 200 stumps,
learning rate 0.08, min leaf 10, deterministic — no subsampling);
seasonal-naive (same weekday last week) as the baseline every model must
beat. Hyperparameters are fixed constants, not tuned on the evaluation
folds. The anchoring design choice *was* informed by seed-42 walk-forward
results, so those numbers are development-informed; seeds 1–3 are reported
as a cross-check on other synthetic draws.

Evaluation is expanding-window walk-forward: 7 folds, minimum train 182
days, 28-day test blocks. Within each fold, fit targets < calibration
targets < test targets (calibration = last 20% of the training period).
Test predictions are one-step-ahead — features for day t may use actual
values from earlier test days, as a daily forecaster would — so they do not
measure multi-day-ahead accuracy. Metrics: MAE, RMSE, sMAPE, R².

Prediction intervals are split-conformal: half-width = the
ceil((n+1)(1-alpha)) rank of |calibration residuals|, alpha=0.10. The
textbook guarantee needs exchangeability, which time series violate, so
coverage and width are measured on the test blocks instead of assumed.
The shipped artifact (train_final) fits on the earliest 80% of feature rows
and calibrates on the latest 20%; it deliberately does not refit on the
calibration slice. Recursive multi-step inference feeds predictions back
as lags; beyond step 1 the half-width scales by sqrt(step) as an explicitly
labelled heuristic.

Permutation importance shuffles one feature column at a time (5 seeded
repeats) on the held-out calibration slice and reports RMSE increase;
correlated features share credit, so small values mean redundancy, not
irrelevance. Intrinsic importance (|standardised ridge coefficient|; split
SSE-gain share for stumps) is stored in the artifact alongside it.
Residual drift compares first vs second half of walk-forward residuals
(mean, MAE, mean shift in pooled-SD units, two-sample KS statistic) plus
per-28-day window MAE. Artifacts are JSON (schema
`retail-demand-forecast/1`) with feature names, target transform, conformal
width, and training provenance including the synthetic-data label; loading
validates schema/features and rejects corrupt widths. No pickle anywhere.

## Threats to validity
Large injected anomalies flatter detection metrics; DiD ground truth is
constant-effect/single-date; decomposition assumes stable seasonality;
bootstrap CIs for the daily mean ignore autocorrelation (labelled in output).
Forecasting: synthetic single series with known weekly/annual structure and
no exogenous drivers, promotions, holidays, or stockouts; injected anomalies
inflate RMSE for every model including the baseline; one-step-ahead
walk-forward accuracy does not transfer to multi-day horizons; conformal
coverage is measured under violated exchangeability; seed-42 numbers
informed one design choice (anchoring), mitigated only partly by reporting
seeds 1–3.
