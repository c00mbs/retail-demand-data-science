"""Leakage-safe feature engineering for one-step-ahead demand forecasting.

Every feature for target day ``t`` is computed only from values strictly
before ``t`` (lags and trailing rolling windows) plus calendar attributes of
day ``t`` itself, which are known in advance. Changing any value at or after
``t`` therefore cannot change the feature row for ``t``; a unit test pins
this down. Rolling statistics use population standard deviation.

Models predict the *deviation from an anchor* -- the median of the same
weekday over the previous four weeks -- and lag/rolling level features are
expressed relative to that anchor. Absolute-level features were tried first
and failed walk-forward evaluation (ridge worse than seasonal-naive): with
one year of trending, annually-seasonal data the level features are so
collinear that the fitted model does not anchor on recent lags, and it
breaks as the annual phase moves past the training range. Anchoring removes
the level from the learning problem; the median (not last week alone) makes
the anchor robust to a single anomalous week. See docs/METHODOLOGY.md.
"""
from __future__ import annotations

import math
from datetime import timedelta

LAGS = (1, 2, 3, 7, 14, 21, 28)
MIN_HISTORY = 28  # longest lag / rolling window

FEATURE_NAMES = (
    [f"lag_{k}_minus_anchor" for k in LAGS]
    + ["roll_mean_7_minus_anchor", "roll_mean_28_minus_anchor",
       "roll_std_7", "roll_std_28",
       "lag1_minus_lag7", "roll_mean_7_minus_28", "same_dow_spread"]
    + [f"dow_{d}" for d in range(7)]  # Monday=0 .. Sunday=6, one-hot
    + ["is_weekend", "dayofyear_sin", "dayofyear_cos"]
)


def _mean(xs):
    return sum(xs) / len(xs)


def _pop_std(xs):
    m = _mean(xs)
    return math.sqrt(sum((x - m) ** 2 for x in xs) / len(xs))


def _check_history(history):
    if len(history) < MIN_HISTORY:
        raise ValueError(f"need at least {MIN_HISTORY} history values, got {len(history)}")
    for v in history:
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
            raise ValueError("history values must be finite numbers")


def anchor_value(history):
    """Median of the same weekday over the previous four weeks."""
    _check_history(history)
    same_dow = sorted(float(history[-k]) for k in (7, 14, 21, 28))
    return (same_dow[1] + same_dow[2]) / 2.0


def feature_row(history, target_date):
    """Return (features, anchor) for predicting the day after history ends.

    ``history`` holds daily values for the days before ``target_date`` (only
    the last 28 are used). The model predicts ``value - anchor``; add the
    anchor back to get a demand forecast. Nothing at or after the target
    day is read.
    """
    _check_history(history)
    h = [float(v) for v in history]
    anchor = anchor_value(h)
    lags = [h[-k] - anchor for k in LAGS]
    last7, last28 = h[-7:], h[-28:]
    rm7, rm28 = _mean(last7), _mean(last28)
    same_dow = [h[-k] for k in (7, 14, 21, 28)]
    dow = target_date.weekday()
    doy = target_date.timetuple().tm_yday
    angle = 2.0 * math.pi * (doy - 1) / 365.25
    row = (
        lags
        + [rm7 - anchor, rm28 - anchor, _pop_std(last7), _pop_std(last28),
           h[-1] - h[-7], rm7 - rm28, max(same_dow) - min(same_dow)]
        + [1.0 if dow == d else 0.0 for d in range(7)]
        + [1.0 if dow >= 5 else 0.0, math.sin(angle), math.cos(angle)]
    )
    return row, anchor


def build_dataset(values, dates):
    """Return (X, y, target_indices, anchors) for every predictable day.

    Row ``i`` predicts ``values[target_indices[i]] - anchors[i]`` from
    earlier values only. Dates must be consecutive calendar days.
    """
    if len(values) != len(dates):
        raise ValueError("values and dates must have the same length")
    if len(values) <= MIN_HISTORY:
        raise ValueError(f"need more than {MIN_HISTORY} days, got {len(values)}")
    for i in range(1, len(dates)):
        if dates[i] - dates[i - 1] != timedelta(days=1):
            raise ValueError("dates must be consecutive calendar days")
    _check_history(values)
    X, y, idx, anchors = [], [], [], []
    for t in range(MIN_HISTORY, len(values)):
        row, anchor = feature_row(values[:t], dates[t])
        X.append(row)
        y.append(float(values[t]))
        idx.append(t)
        anchors.append(anchor)
    return X, y, idx, anchors
