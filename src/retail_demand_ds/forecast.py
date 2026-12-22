"""Walk-forward evaluation, split-conformal prediction intervals,
permutation importance, residual-drift diagnostics, and JSON model
artifacts with recursive multi-step inference.

Evaluation protocol (no leakage):
- Expanding-window walk-forward folds. In each fold the model is fitted on
  the earliest training rows, calibrated for conformal intervals on the
  next (chronologically later) slice of the training period, and scored on
  a still-later test block. Fit targets < calibration targets < test
  targets, always.
- Test predictions are one-step-ahead: the feature row for test day ``t``
  uses actual values before ``t`` (including earlier test days, which are
  in the past relative to ``t``). This matches how a daily forecaster is
  actually used and is not leakage; multi-step-ahead error would be larger.
- Split conformal: interval half-width is the finite-sample-corrected
  quantile of |residual| on the calibration slice. The textbook coverage
  guarantee assumes exchangeability, which time series violate, so coverage
  is *measured* on the walk-forward test blocks rather than assumed.
"""
from __future__ import annotations

import json
import math
import random
from datetime import timedelta

from .features import FEATURE_NAMES, MIN_HISTORY, build_dataset, feature_row
from .models import make_model, model_from_dict, regression_metrics, rmse

ARTIFACT_SCHEMA = "retail-demand-forecast/1"


# ---------------------------------------------------------------- conformal
def conformal_quantile(abs_residuals, alpha=0.10):
    """Split-conformal half-width for a (1-alpha) interval.

    Uses rank ceil((n+1)(1-alpha)) of the sorted absolute calibration
    residuals (capped at n), the standard finite-sample correction.
    """
    if not abs_residuals:
        raise ValueError("need at least one calibration residual")
    if not 0 < alpha < 1:
        raise ValueError("alpha must be in (0, 1)")
    ordered = sorted(abs_residuals)
    rank = min(len(ordered), math.ceil((len(ordered) + 1) * (1.0 - alpha)))
    return ordered[rank - 1]


# ------------------------------------------------------------- walk-forward
def _fold_bounds(n_days, min_train, fold_size):
    if min_train <= MIN_HISTORY or fold_size < 1:
        raise ValueError("min_train must exceed the feature warm-up; fold_size >= 1")
    bounds = []
    start = min_train
    while start < n_days:
        bounds.append((start, min(start + fold_size, n_days)))
        start += fold_size
    if not bounds:
        raise ValueError("series too short for any walk-forward fold")
    return bounds


def walk_forward(values, dates, kind, min_train=182, fold_size=28,
                 calibration_fraction=0.20, alpha=0.10):
    """Expanding-window one-step-ahead evaluation of one model kind."""
    X, y, target_idx, anchors = build_dataset(values, dates)
    row_of = {t: i for i, t in enumerate(target_idx)}
    folds, y_true, y_pred, lower, upper = [], [], [], [], []
    for test_start, test_end in _fold_bounds(len(values), min_train, fold_size):
        train_rows = [row_of[t] for t in target_idx if t < test_start]
        n_cal = max(14, round(len(train_rows) * calibration_fraction))
        fit_rows, cal_rows = train_rows[:-n_cal], train_rows[-n_cal:]
        if len(fit_rows) < 30:
            raise ValueError("training slice too small; increase min_train")
        test_rows = [row_of[t] for t in range(test_start, test_end)]
        model = make_model(kind)
        if kind == "seasonal_naive":
            cal_pred = [model.predict_from_history(values[:target_idx[i]])
                        for i in cal_rows]
            fold_pred = [model.predict_from_history(values[:t])
                         for t in range(test_start, test_end)]
        else:
            # ML models learn the deviation from the same-weekday anchor;
            # predictions are reconstructed by adding the anchor back.
            model.fit([X[i] for i in fit_rows],
                      [y[i] - anchors[i] for i in fit_rows])
            cal_pred = [anchors[i] + d for i, d in zip(
                cal_rows, model.predict([X[i] for i in cal_rows]))]
            fold_pred = [anchors[i] + d for i, d in zip(
                test_rows, model.predict([X[i] for i in test_rows]))]
        half = conformal_quantile(
            [abs(y[i] - p) for i, p in zip(cal_rows, cal_pred)], alpha=alpha)
        fold_true = [y[i] for i in test_rows]
        folds.append({
            "fit_target_range": [target_idx[fit_rows[0]], target_idx[fit_rows[-1]]],
            "calibration_target_range": [target_idx[cal_rows[0]],
                                         target_idx[cal_rows[-1]]],
            "test_target_range": [test_start, test_end - 1],
            "conformal_half_width": half,
            "metrics": regression_metrics(fold_true, fold_pred),
        })
        y_true += fold_true
        y_pred += fold_pred
        lower += [p - half for p in fold_pred]
        upper += [p + half for p in fold_pred]
    residuals = [a - b for a, b in zip(y_true, y_pred)]
    covered = sum(1 for a, lo, hi in zip(y_true, lower, upper) if lo <= a <= hi)
    return {
        "kind": kind,
        "folds": folds,
        "y_true": y_true, "y_pred": y_pred, "residuals": residuals,
        "lower": lower, "upper": upper,
        "metrics": regression_metrics(y_true, y_pred),
        "interval_alpha": alpha,
        "interval_coverage": covered / len(y_true),
        "mean_interval_width": sum(hi - lo for lo, hi in zip(lower, upper)) / len(y_true),
    }


def compare_models(values, dates, kinds=("seasonal_naive", "ridge", "gbstumps"),
                   **kwargs):
    """Walk-forward results for each kind on identical folds."""
    return {kind: walk_forward(values, dates, kind, **kwargs) for kind in kinds}


# -------------------------------------------------------- importance / drift
def permutation_importance(model, X, y, feature_names=FEATURE_NAMES,
                           n_repeats=5, seed=42):
    """Increase in RMSE when one feature column is shuffled (seeded).

    Measured on rows the model was not fitted on. Correlated features
    (e.g. lag_7 and roll_mean_7) share credit, so a small value means
    "redundant given the rest", not necessarily "irrelevant".
    """
    if n_repeats < 1:
        raise ValueError("n_repeats must be >= 1")
    baseline = rmse(y, model.predict(X))
    rng = random.Random(seed)
    results = []
    for j, name in enumerate(feature_names):
        deltas = []
        for _ in range(n_repeats):
            column = [row[j] for row in X]
            rng.shuffle(column)
            shuffled = [row[:j] + [column[i]] + row[j + 1:]
                        for i, row in enumerate(X)]
            deltas.append(rmse(y, model.predict(shuffled)) - baseline)
        results.append({"feature": name,
                        "rmse_increase_mean": sum(deltas) / len(deltas),
                        "rmse_increase_min": min(deltas),
                        "rmse_increase_max": max(deltas)})
    results.sort(key=lambda r: -r["rmse_increase_mean"])
    return {"baseline_rmse": baseline, "n_rows": len(X),
            "n_repeats": n_repeats, "features": results}


def ks_statistic(a, b):
    """Two-sample Kolmogorov-Smirnov D statistic, from scratch."""
    if not a or not b:
        raise ValueError("both samples must be non-empty")
    sa, sb = sorted(a), sorted(b)
    ia = ib = 0
    d = 0.0
    for v in sorted(set(sa + sb)):
        while ia < len(sa) and sa[ia] <= v:
            ia += 1
        while ib < len(sb) and sb[ib] <= v:
            ib += 1
        d = max(d, abs(ia / len(sa) - ib / len(sb)))
    return d


def residual_drift(residuals, window=28):
    """Compare early vs late walk-forward residuals (drift check).

    Reports mean/MAE in each half, the KS distance between the halves, the
    mean shift in pooled-SD units, and per-window MAE. This detects that
    errors changed; it does not by itself say why.
    """
    if len(residuals) < 2 * window:
        raise ValueError("need at least two full windows of residuals")
    half = len(residuals) // 2
    first, second = residuals[:half], residuals[half:]

    def mean(xs):
        return sum(xs) / len(xs)

    def mae(xs):
        return sum(abs(x) for x in xs) / len(xs)

    pooled_sd = math.sqrt(
        sum((x - mean(residuals)) ** 2 for x in residuals) / len(residuals))
    windows = [mae(residuals[i:i + window])
               for i in range(0, len(residuals) - window + 1, window)]
    return {
        "n": len(residuals),
        "first_half_mean": mean(first), "second_half_mean": mean(second),
        "first_half_mae": mae(first), "second_half_mae": mae(second),
        "mean_shift_pooled_sd": ((mean(second) - mean(first)) / pooled_sd
                                 if pooled_sd > 0 else 0.0),
        "ks_statistic_halves": ks_statistic(first, second),
        "window_mae": windows, "window_size": window,
    }


# ------------------------------------------------------------ final artifact
def train_final(values, dates, kind="ridge", calibration_fraction=0.20,
                alpha=0.10, data_label="synthetic"):
    """Fit on the earliest rows, calibrate conformal width on the latest.

    The shipped model deliberately does not train on the calibration slice:
    refitting on all data and reusing the quantile would break the
    split-conformal logic. The cost is ~20% less training data, stated in
    the artifact metadata.
    """
    if kind == "seasonal_naive":
        raise ValueError("seasonal_naive has no fitted parameters to ship")
    X, y, target_idx, anchors = build_dataset(values, dates)
    n_cal = max(14, round(len(X) * calibration_fraction))
    fit_X = X[:-n_cal]
    fit_dev = [y[i] - anchors[i] for i in range(len(X) - n_cal)]
    cal_X, cal_y = X[-n_cal:], y[-n_cal:]
    cal_anchors = anchors[-n_cal:]
    model = make_model(kind).fit(fit_X, fit_dev)
    cal_pred = [a + d for a, d in zip(cal_anchors, model.predict(cal_X))]
    half = conformal_quantile([abs(a - b) for a, b in zip(cal_y, cal_pred)],
                              alpha=alpha)
    return {
        "schema": ARTIFACT_SCHEMA,
        "model": model.to_dict(),
        "feature_names": list(FEATURE_NAMES),
        "target_transform": "value minus median of same weekday, previous 4 weeks",
        "conformal": {"alpha": alpha, "half_width": half,
                      "n_calibration_rows": n_cal},
        "training": {
            "data_label": data_label,
            "n_days": len(values),
            "start_date": dates[0].isoformat(),
            "end_date": dates[-1].isoformat(),
            "n_fit_rows": len(fit_X),
            "fit_target_range": [target_idx[0], target_idx[len(fit_X) - 1]],
            "calibration_target_range": [target_idx[len(fit_X)], target_idx[-1]],
            "calibration_metrics": regression_metrics(cal_y, cal_pred),
        },
        # RMSE on deviations equals RMSE on reconstructed forecasts (the
        # anchor is a per-row constant), so importance uses deviations.
        "permutation_importance_calibration": permutation_importance(
            model, cal_X, [a - b for a, b in zip(cal_y, cal_anchors)]),
        "intrinsic_importance": model.intrinsic_importance(FEATURE_NAMES),
    }


def save_artifact(artifact, path):
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(artifact, fh, indent=2, sort_keys=True)
        fh.write("\n")
    return path


def load_artifact(path):
    with open(path, encoding="utf-8") as fh:
        artifact = json.load(fh)
    if artifact.get("schema") != ARTIFACT_SCHEMA:
        raise ValueError(f"unsupported artifact schema: {artifact.get('schema')!r}")
    if artifact.get("feature_names") != list(FEATURE_NAMES):
        raise ValueError("artifact feature_names do not match this code version")
    model_from_dict(artifact["model"])  # validate eagerly
    half = artifact["conformal"]["half_width"]
    if not isinstance(half, (int, float)) or not math.isfinite(half) or half < 0:
        raise ValueError("corrupt conformal half_width in artifact")
    return artifact


def predict_next(artifact, history_values, history_dates, horizon=1):
    """Recursive forecast for the ``horizon`` days after the history ends.

    Step 1 carries the split-conformal interval. Later steps feed the
    model's own predictions back as lags, so errors compound; their
    half-width is scaled by sqrt(step) as a labelled heuristic, not a
    conformal guarantee.
    """
    if not 1 <= horizon <= 28:
        raise ValueError("horizon must be in [1, 28]")
    if len(history_values) != len(history_dates):
        raise ValueError("history values/dates length mismatch")
    if len(history_values) < MIN_HISTORY:
        raise ValueError(f"need at least {MIN_HISTORY} history days")
    for i in range(1, len(history_dates)):
        if history_dates[i] - history_dates[i - 1] != timedelta(days=1):
            raise ValueError("history dates must be consecutive calendar days")
    model = model_from_dict(artifact["model"])
    half = float(artifact["conformal"]["half_width"])
    values = [float(v) for v in history_values]
    out = []
    for step in range(1, horizon + 1):
        target_date = history_dates[-1] + timedelta(days=step)
        row, anchor = feature_row(values, target_date)
        point = anchor + model.predict([row])[0]
        width = half * math.sqrt(step)
        out.append({
            "date": target_date.isoformat(), "step": step,
            "prediction": point,
            "lower": point - width, "upper": point + width,
            "interval_basis": ("split-conformal" if step == 1
                               else "heuristic sqrt(step) scaling of conformal width"),
        })
        values.append(point)
    return out
