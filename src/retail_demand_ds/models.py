"""From-scratch regression models (stdlib only): ridge regression solved via
the normal equations with Gaussian elimination, gradient-boosted decision
stumps with exhaustive split search, and a seasonal-naive baseline.

No third-party ML library is used anywhere; every fitted quantity is plain
Python floats so models serialise to auditable JSON (see forecast.py).
"""
from __future__ import annotations

import math


# ---------------------------------------------------------------- metrics
def _check_pair(y_true, y_pred):
    if len(y_true) != len(y_pred) or not y_true:
        raise ValueError("y_true and y_pred must be non-empty and equal length")


def mae(y_true, y_pred):
    _check_pair(y_true, y_pred)
    return sum(abs(a - b) for a, b in zip(y_true, y_pred)) / len(y_true)


def rmse(y_true, y_pred):
    _check_pair(y_true, y_pred)
    return math.sqrt(sum((a - b) ** 2 for a, b in zip(y_true, y_pred)) / len(y_true))


def smape(y_true, y_pred):
    """Symmetric MAPE as a fraction in [0, 2]; 0/0 terms count as 0."""
    _check_pair(y_true, y_pred)
    total = 0.0
    for a, b in zip(y_true, y_pred):
        denom = (abs(a) + abs(b)) / 2.0
        total += 0.0 if denom == 0 else abs(a - b) / denom
    return total / len(y_true)


def r2(y_true, y_pred):
    _check_pair(y_true, y_pred)
    m = sum(y_true) / len(y_true)
    ss_tot = sum((a - m) ** 2 for a in y_true)
    if ss_tot == 0:
        raise ValueError("R^2 undefined for constant y_true")
    return 1.0 - sum((a - b) ** 2 for a, b in zip(y_true, y_pred)) / ss_tot


def regression_metrics(y_true, y_pred):
    return {"n": len(y_true), "mae": mae(y_true, y_pred),
            "rmse": rmse(y_true, y_pred), "smape": smape(y_true, y_pred),
            "r2": r2(y_true, y_pred)}


# ------------------------------------------------------------- linear algebra
def solve_linear(A, b):
    """Solve A x = b by Gaussian elimination with partial pivoting."""
    n = len(b)
    if len(A) != n or any(len(row) != n for row in A):
        raise ValueError("A must be square and match b")
    M = [list(map(float, A[i])) + [float(b[i])] for i in range(n)]
    for col in range(n):
        piv = max(range(col, n), key=lambda r: abs(M[r][col]))
        if abs(M[piv][col]) < 1e-12:
            raise ValueError("singular matrix")
        M[col], M[piv] = M[piv], M[col]
        for r in range(col + 1, n):
            factor = M[r][col] / M[col][col]
            for c in range(col, n + 1):
                M[r][c] -= factor * M[col][c]
    x = [0.0] * n
    for i in range(n - 1, -1, -1):
        x[i] = (M[i][n] - sum(M[i][j] * x[j] for j in range(i + 1, n))) / M[i][i]
    return x


def _validate_Xy(X, y):
    if not X or len(X) != len(y):
        raise ValueError("X and y must be non-empty and equal length")
    width = len(X[0])
    if width == 0 or any(len(row) != width for row in X):
        raise ValueError("X rows must share a non-zero width")
    for row in X:
        for v in row:
            if not math.isfinite(v):
                raise ValueError("X must contain only finite values")
    if any(not math.isfinite(v) for v in y):
        raise ValueError("y must contain only finite values")
    return width


class RidgeRegressor:
    """Ridge regression on standardised features.

    The scaler (feature means/stds) and target mean are estimated on the
    training rows only and stored with the model; the intercept is the
    training target mean and is not penalised. ``alpha`` penalises the
    standardised coefficients, so its scale does not depend on feature units.
    """

    kind = "ridge"

    def __init__(self, alpha=10.0):
        if alpha < 0:
            raise ValueError("alpha must be >= 0")
        self.alpha = float(alpha)

    def fit(self, X, y):
        width = _validate_Xy(X, y)
        n = len(X)
        self.feature_means_ = [sum(row[j] for row in X) / n for j in range(width)]
        self.feature_stds_ = []
        for j in range(width):
            var = sum((row[j] - self.feature_means_[j]) ** 2 for row in X) / n
            std = math.sqrt(var)
            self.feature_stds_.append(std if std > 0 else 1.0)
        self.y_mean_ = sum(y) / n
        Z = [[(row[j] - self.feature_means_[j]) / self.feature_stds_[j]
              for j in range(width)] for row in X]
        yc = [v - self.y_mean_ for v in y]
        A = [[sum(Z[i][a] * Z[i][b] for i in range(n)) + (self.alpha if a == b else 0.0)
              for b in range(width)] for a in range(width)]
        rhs = [sum(Z[i][a] * yc[i] for i in range(n)) for a in range(width)]
        self.coef_ = solve_linear(A, rhs)  # standardised-feature coefficients
        return self

    def predict(self, X):
        if not hasattr(self, "coef_"):
            raise ValueError("model is not fitted")
        out = []
        for row in X:
            if len(row) != len(self.coef_):
                raise ValueError("feature width mismatch")
            out.append(self.y_mean_ + sum(
                self.coef_[j] * (row[j] - self.feature_means_[j]) / self.feature_stds_[j]
                for j in range(len(row))))
        return out

    def intrinsic_importance(self, feature_names):
        """|standardised coefficient| per feature, largest first."""
        pairs = sorted(zip(feature_names, (abs(c) for c in self.coef_)),
                       key=lambda p: -p[1])
        return [{"feature": name, "importance": value} for name, value in pairs]

    def to_dict(self):
        return {"kind": self.kind, "alpha": self.alpha,
                "feature_means": self.feature_means_,
                "feature_stds": self.feature_stds_,
                "y_mean": self.y_mean_, "coef": self.coef_}

    @classmethod
    def from_dict(cls, d):
        model = cls(alpha=d["alpha"])
        model.feature_means_ = [float(v) for v in d["feature_means"]]
        model.feature_stds_ = [float(v) for v in d["feature_stds"]]
        model.y_mean_ = float(d["y_mean"])
        model.coef_ = [float(v) for v in d["coef"]]
        if not (len(model.feature_means_) == len(model.feature_stds_)
                == len(model.coef_)):
            raise ValueError("corrupt ridge artifact: length mismatch")
        return model


class GradientBoostedStumps:
    """Gradient boosting (squared loss) over depth-1 trees, from scratch.

    Each stump is chosen by exhaustive search over every feature and every
    midpoint threshold between distinct sorted values, minimising residual
    SSE subject to ``min_leaf`` rows per side. Feature sort orders are
    computed once per fit; each stump then scans cumulative sums, so a fit
    is O(n_estimators * n_features * n_rows). Deterministic: no row or
    feature subsampling, ties broken by first feature/threshold encountered.
    """

    kind = "gbstumps"

    def __init__(self, n_estimators=200, learning_rate=0.08, min_leaf=10):
        if n_estimators < 1 or not 0 < learning_rate <= 1 or min_leaf < 1:
            raise ValueError("invalid boosting hyperparameters")
        self.n_estimators = int(n_estimators)
        self.learning_rate = float(learning_rate)
        self.min_leaf = int(min_leaf)

    def fit(self, X, y):
        width = _validate_Xy(X, y)
        n = len(X)
        if n < 2 * self.min_leaf:
            raise ValueError("not enough rows for min_leaf")
        self.init_ = sum(y) / n
        pred = [self.init_] * n
        orders = [sorted(range(n), key=lambda i, j=j: X[i][j]) for j in range(width)]
        sorted_vals = [[X[i][j] for i in orders[j]] for j in range(width)]
        self.stumps_ = []
        self._gain = [0.0] * width
        for _ in range(self.n_estimators):
            resid = [y[i] - pred[i] for i in range(n)]
            total = sum(resid)
            total_sq = sum(r * r for r in resid)
            best = None  # (sse, feature, threshold, left_value, right_value)
            min_leaf = self.min_leaf
            for j in range(width):
                vals = sorted_vals[j]
                ordered_resid = [resid[i] for i in orders[j]]
                left_sum = left_sq = 0.0
                for k in range(n - 1):
                    r = ordered_resid[k]
                    left_sum += r
                    left_sq += r * r
                    left_n = k + 1
                    if left_n < min_leaf or n - left_n < min_leaf:
                        continue
                    x_here, x_next = vals[k], vals[k + 1]
                    if x_next == x_here:
                        continue
                    right_sum = total - left_sum
                    sse = (left_sq - left_sum ** 2 / left_n
                           + (total_sq - left_sq) - right_sum ** 2 / (n - left_n))
                    if best is None or sse < best[0] - 1e-12:
                        best = (sse, j, (x_here + x_next) / 2.0,
                                left_sum / left_n, right_sum / (n - left_n))
            if best is None:
                break
            sse, j, threshold, left_value, right_value = best
            gain = total_sq - total ** 2 / n - sse
            if gain <= 1e-12:
                break
            self._gain[j] += gain
            self.stumps_.append({"feature": j, "threshold": threshold,
                                 "left": left_value, "right": right_value})
            for i in range(n):
                pred[i] += self.learning_rate * (
                    left_value if X[i][j] <= threshold else right_value)
        self._stump_tuples = [(s["feature"], s["threshold"], s["left"],
                               s["right"]) for s in self.stumps_]
        return self

    def predict(self, X):
        if not hasattr(self, "stumps_"):
            raise ValueError("model is not fitted")
        width = max((s[0] for s in self._stump_tuples), default=-1) + 1
        lr, init, stumps = self.learning_rate, self.init_, self._stump_tuples
        out = []
        for row in X:
            if len(row) < width:
                raise ValueError("feature width mismatch")
            value = init
            for j, threshold, left, right in stumps:
                value += lr * (left if row[j] <= threshold else right)
            out.append(value)
        return out

    def intrinsic_importance(self, feature_names):
        """Share of total split SSE gain per feature, largest first."""
        total = sum(self._gain)
        pairs = sorted(zip(feature_names, self._gain), key=lambda p: -p[1])
        return [{"feature": name,
                 "importance": (value / total if total > 0 else 0.0)}
                for name, value in pairs]

    def to_dict(self):
        return {"kind": self.kind, "n_estimators": self.n_estimators,
                "learning_rate": self.learning_rate, "min_leaf": self.min_leaf,
                "init": self.init_, "stumps": self.stumps_,
                "gain": self._gain}

    @classmethod
    def from_dict(cls, d):
        model = cls(n_estimators=d["n_estimators"],
                    learning_rate=d["learning_rate"], min_leaf=d["min_leaf"])
        model.init_ = float(d["init"])
        model.stumps_ = [{"feature": int(s["feature"]),
                          "threshold": float(s["threshold"]),
                          "left": float(s["left"]), "right": float(s["right"])}
                         for s in d["stumps"]]
        model._gain = [float(v) for v in d["gain"]]
        model._stump_tuples = [(s["feature"], s["threshold"], s["left"],
                                s["right"]) for s in model.stumps_]
        return model


class SeasonalNaive:
    """Baseline: predict the value from the same weekday last week.

    Any ML model that cannot beat this on walk-forward data has not earned
    its complexity; the eval reports it alongside every model.
    """

    kind = "seasonal_naive"

    def __init__(self, period=7):
        if period < 1:
            raise ValueError("period must be >= 1")
        self.period = int(period)

    def predict_from_history(self, history):
        if len(history) < self.period:
            raise ValueError("history shorter than seasonal period")
        return float(history[-self.period])


MODEL_KINDS = ("seasonal_naive", "ridge", "gbstumps")


def make_model(kind):
    if kind == "ridge":
        return RidgeRegressor(alpha=10.0)
    if kind == "gbstumps":
        return GradientBoostedStumps(n_estimators=200, learning_rate=0.08,
                                     min_leaf=10)
    if kind == "seasonal_naive":
        return SeasonalNaive(period=7)
    raise ValueError(f"unknown model kind: {kind!r} (expected one of {MODEL_KINDS})")


def model_from_dict(d):
    kind = d.get("kind")
    if kind == "ridge":
        return RidgeRegressor.from_dict(d)
    if kind == "gbstumps":
        return GradientBoostedStumps.from_dict(d)
    raise ValueError(f"cannot load model kind {kind!r} from artifact")
