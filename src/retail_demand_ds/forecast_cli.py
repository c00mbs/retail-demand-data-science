"""Train / evaluate / predict CLI for the ML forecasting pipeline.

Examples (from the repo root):
  PYTHONPATH=src python3 -m retail_demand_ds.forecast_cli evaluate
  PYTHONPATH=src python3 -m retail_demand_ds.forecast_cli train \
      --model gbstumps --out /tmp/model.json
  PYTHONPATH=src python3 -m retail_demand_ds.forecast_cli predict \
      --model /tmp/model.json --input history.csv --horizon 7

Without ``--input``, training/evaluation use the seeded SYNTHETIC series
from data.py and say so in the output. ``--input`` is a CSV with header
``date,value`` and one row per consecutive day. Artifacts are plain JSON
(no pickle), so a saved model can be inspected before it is trusted.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from datetime import date

from .data import generate_daily_demand
from .forecast import (compare_models, load_artifact, predict_next,
                       residual_drift, save_artifact, train_final)
from .models import MODEL_KINDS


def read_history_csv(path):
    dates, values = [], []
    with open(path, newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        if reader.fieldnames is None or set(reader.fieldnames) < {"date", "value"}:
            raise ValueError("CSV must have a header with date,value columns")
        for line, row in enumerate(reader, start=2):
            try:
                dates.append(date.fromisoformat(row["date"].strip()))
                values.append(float(row["value"]))
            except (ValueError, AttributeError) as exc:
                raise ValueError(f"bad CSV row at line {line}: {row!r}") from exc
    if not dates:
        raise ValueError("CSV contains no data rows")
    return values, dates


def _series(args):
    if args.input:
        values, dates = read_history_csv(args.input)
        return values, dates, "user-supplied CSV (not verified by this tool)"
    d = generate_daily_demand(n_days=args.n_days, seed=args.seed)
    return d["values"], d["dates"], f"SYNTHETIC seeded series (seed={args.seed})"


def _round(obj):
    if isinstance(obj, float):
        return round(obj, 4)
    if isinstance(obj, dict):
        return {k: _round(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_round(v) for v in obj]
    return obj


def cmd_evaluate(args):
    values, dates, label = _series(args)
    results = compare_models(values, dates)
    summary = {"data": label, "protocol": "expanding walk-forward, "
               "one-step-ahead, split-conformal 90% intervals", "models": {}}
    for kind, r in results.items():
        drift = residual_drift(r["residuals"])
        summary["models"][kind] = {
            "metrics": r["metrics"],
            "interval_coverage_90": r["interval_coverage"],
            "mean_interval_width": r["mean_interval_width"],
            "n_folds": len(r["folds"]),
            "residual_drift": {k: drift[k] for k in (
                "first_half_mean", "second_half_mean", "first_half_mae",
                "second_half_mae", "mean_shift_pooled_sd",
                "ks_statistic_halves")},
        }
    print(json.dumps(_round(summary), indent=2, sort_keys=True))
    return 0


def cmd_train(args):
    values, dates, label = _series(args)
    artifact = train_final(values, dates, kind=args.model, data_label=label)
    save_artifact(artifact, args.out)
    print(json.dumps(_round({
        "artifact": args.out, "model": args.model, "data": label,
        "training": artifact["training"], "conformal": artifact["conformal"],
        "permutation_importance_top5":
            artifact["permutation_importance_calibration"]["features"][:5],
    }), indent=2, sort_keys=True))
    return 0


def cmd_predict(args):
    artifact = load_artifact(args.model)
    values, dates = read_history_csv(args.input)
    forecasts = predict_next(artifact, values, dates, horizon=args.horizon)
    print(json.dumps(_round({
        "model_kind": artifact["model"]["kind"],
        "trained_on": artifact["training"]["data_label"],
        "conformal_alpha": artifact["conformal"]["alpha"],
        "forecasts": forecasts,
    }), indent=2, sort_keys=True))
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(prog="retail_demand_ds.forecast_cli",
                                     description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    def add_series_args(p):
        p.add_argument("--input", help="CSV with date,value columns "
                                       "(default: seeded synthetic series)")
        p.add_argument("--seed", type=int, default=42)
        p.add_argument("--n-days", type=int, default=364)

    p_eval = sub.add_parser("evaluate", help="walk-forward model comparison")
    add_series_args(p_eval)
    p_eval.set_defaults(func=cmd_evaluate)

    p_train = sub.add_parser("train", help="fit and save a JSON model artifact")
    add_series_args(p_train)
    p_train.add_argument("--model", choices=[k for k in MODEL_KINDS
                                             if k != "seasonal_naive"],
                         default="ridge")
    p_train.add_argument("--out", required=True, help="artifact JSON path")
    p_train.set_defaults(func=cmd_train)

    p_pred = sub.add_parser("predict", help="forecast from a saved artifact")
    p_pred.add_argument("--model", required=True, help="artifact JSON path")
    p_pred.add_argument("--input", required=True,
                        help="CSV history with date,value columns (>=28 days)")
    p_pred.add_argument("--horizon", type=int, default=1)
    p_pred.set_defaults(func=cmd_predict)

    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except (ValueError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
