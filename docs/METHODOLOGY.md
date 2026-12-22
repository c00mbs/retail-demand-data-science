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

## Threats to validity
Large injected anomalies flatter detection metrics; DiD ground truth is
constant-effect/single-date; decomposition assumes stable seasonality;
bootstrap CIs for the daily mean ignore autocorrelation (labelled in output).
