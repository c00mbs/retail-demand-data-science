# retail-demand-data-science

Retail demand analysis implemented from scratch in pure Python (standard
library only): classical time-series decomposition, robust anomaly detection
(median/MAD + CUSUM), difference-in-differences causal estimation with
placebo and permutation falsification, bootstrap confidence intervals, and
data-quality checks. Includes an executed Jupyter notebook
(`notebooks/demand_analysis.ipynb`) whose outputs were produced by running
this code.

> **Data honesty:** every dataset here is **synthetic/fictional**, generated
> by seeded formulas in `src/retail_demand_ds/data.py` with known ground
> truths (injected anomaly indices, a known treatment effect). No real
> store, company, or person was measured. Results validate the *methods*
> against known structure; they are not findings about any real retailer.

## Problem

Two questions retail operators actually ask: (1) "Is today's demand unusual,
or is it just Saturday?" — needs decomposition before anomaly detection, or
weekly seasonality gets flagged as incidents. (2) "Did the intervention
(promo, remodel, staffing change) actually lift demand?" — needs a causal
design with falsification checks, not a before/after comparison that credits
the intervention for trend and seasonality. This project implements both,
with the assumptions stated and probed rather than hidden.

## Architecture

```
src/retail_demand_ds/
  decomposition.py  Additive trend/seasonal/residual (centred MA, 2xMA for
                    even periods); edge trend/residual are None, not invented
  anomaly.py        Median/MAD modified z-scores; two-sided CUSUM;
                    precision/recall against known injected anomalies
  did.py            Difference-in-differences at unit level, Welch SE,
                    unit-bootstrap CI, placebo timing, permutation placebo
  bootstrap.py      Seeded percentile bootstrap
  quality.py        Missing/duplicate/gap/negative/non-finite/stuck-run checks
  data.py           Seeded synthetic generators with recorded ground truth
  config.py         Strict config validation
  __main__.py       Demo CLI
eval/run_eval.py    Deterministic evaluation harness
notebooks/          Executed analysis notebook (real outputs)
tests/              unittest suite importing the real modules
docs/               METHODOLOGY.md, EVAL_RESULTS.md
```

## Quickstart

```bash
python3 -m unittest discover -s tests -v     # 18 tests
python3 eval/run_eval.py                     # deterministic
PYTHONPATH=src python3 -m retail_demand_ds config.example.json
docker build -t retail-demand-data-science . && docker run --rm retail-demand-data-science
```

No dependencies (Python 3.11+). The notebook is plain `.ipynb` JSON; open it
in Jupyter, or read the stored outputs without running anything.

## Measured results (synthetic data, seed 42 unless noted)

- **Decomposition:** max reconstruction error 5.7e-14 (exact where trend is
  defined); residual SD 27.15 with injected anomalies vs 16.24 on the
  anomaly-free series (generating noise sd=17). Seasonal indices recover the
  Saturday peak (+78.2) and Monday trough (-71.6). Trend slope recovers the
  true 0.35 units/day as 0.3498 when the annual wave is removed; with the
  wave present a single-year linear slope is aliased (0.1924) — documented,
  not hidden.
- **Anomaly detection (12 injected):** MAD on residuals — precision 1.000,
  recall 1.000 (seed 42); across seeds 1–3 precision 0.923–1.000, recall
  0.917–1.000. CUSUM — precision 1.000, recall 0.667: it is a level-shift
  detector, and the eval says so instead of tuning it into a spike detector.
- **Difference-in-differences (true effect +12.0 units/week):** estimate
  **11.46**, SE 1.13, 95% CI [9.24, 13.68], bootstrap CI [9.17, 13.57].
  Placebo timing (fake cutoff in pre-period, true 0): -0.71 (SE 2.01).
  Permutation placebo: p=0.0010. Null-effect panel: -0.54 (SE 1.13).
  Across seeds 1–5 estimates range 8.00–13.21 — sampling variability is
  reported, including the seed whose error is -4.00.
- **Data quality:** clean series passes; a deliberately corrupted copy
  (missing, negative, duplicate date) is caught on all counts.

Full output: [`docs/EVAL_RESULTS.md`](docs/EVAL_RESULTS.md).
Assumptions: [`docs/METHODOLOGY.md`](docs/METHODOLOGY.md).

## Design decisions

- **Decompose first, detect on residuals** — seasonality is structure, not
  anomaly. Median/MAD because mean/SD are inflated by the very spikes being
  hunted.
- **DiD inference at the store level**, not store-week: weeks within a store
  are not independent, and pretending otherwise understates the SE.
- **Falsification built in**: placebo timing + label permutation ship with
  the estimator, because an effect estimate without them is half a result.
- **Edges are None** in the decomposition rather than extrapolated values
  dressed as observations.
- **Quality checks report, never silently fix** — imputation is a modelling
  decision, not a cleaning default.

## Limits

- Synthetic data: parallel trends holds by construction in the DiD panel and
  anomalies are large (85–140 units vs noise sd 17). Real data will be
  messier; precision/recall and effect recovery here are upper-bound-style
  sanity checks of the implementation, not expected field performance.
- Classical decomposition assumes stable additive seasonality; it will smear
  level shifts into trend/seasonal components. No STL robustness iterations,
  no multiplicative form, no holiday effects.
- DiD identifies causality only under parallel trends, no anticipation, and
  no spillover — placebos probe but cannot prove these. Single treatment
  date, constant effect; no staggered-adoption estimator.
- The mean-demand bootstrap CI is iid and therefore understates uncertainty
  under autocorrelation/seasonality; the eval output labels this explicitly.
