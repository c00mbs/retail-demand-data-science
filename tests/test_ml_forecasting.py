import contextlib, csv, io, json, pathlib, random, sys, tempfile, unittest
from datetime import date, timedelta
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
from retail_demand_ds.data import generate_daily_demand
from retail_demand_ds.features import (FEATURE_NAMES, anchor_value,
                                       build_dataset, feature_row)
from retail_demand_ds.models import (GradientBoostedStumps, RidgeRegressor,
                                     SeasonalNaive, mae, r2, rmse, smape,
                                     solve_linear)
from retail_demand_ds.forecast import (compare_models, conformal_quantile,
                                       ks_statistic, load_artifact,
                                       permutation_importance, predict_next,
                                       residual_drift, save_artifact,
                                       train_final, walk_forward)
from retail_demand_ds.forecast_cli import main as cli_main


class TestFeatures(unittest.TestCase):
    def setUp(self):
        self.d = generate_daily_demand(n_days=364, seed=42)

    def test_no_leakage_future_values_do_not_change_row(self):
        values, dates = self.d["values"], self.d["dates"]
        row_before, anchor_before = feature_row(values[:100], dates[100])
        mutated = values[:]
        for i in range(100, len(mutated)):
            mutated[i] = 99999.0
        row_after, anchor_after = feature_row(mutated[:100], dates[100])
        self.assertEqual(row_before, row_after)
        self.assertEqual(anchor_before, anchor_after)

    def test_anchor_is_median_same_weekday_and_robust(self):
        history = [100.0] * 28
        history[-7], history[-14], history[-21], history[-28] = 110, 120, 130, 10000
        # median of (110, 120, 130, 10000) ignores the anomalous week
        self.assertEqual(anchor_value(history), 125.0)

    def test_dataset_shapes_and_calendar(self):
        X, y, idx, anchors = build_dataset(self.d["values"], self.d["dates"])
        self.assertEqual(len(X), 364 - 28)
        self.assertTrue(all(len(row) == len(FEATURE_NAMES) for row in X))
        self.assertEqual(idx[0], 28)
        dow_cols = [FEATURE_NAMES.index(f"dow_{k}") for k in range(7)]
        for row, t in zip(X, idx):
            self.assertEqual(sum(row[j] for j in dow_cols), 1.0)
            self.assertEqual(row[dow_cols[self.d["dates"][t].weekday()]], 1.0)

    def test_rejects_gaps_short_and_nonfinite(self):
        dates = [date(2025, 1, 1) + timedelta(days=i) for i in range(40)]
        gapped = dates[:]
        gapped[10] += timedelta(days=1)
        with self.assertRaises(ValueError):
            build_dataset([1.0] * 40, gapped)
        with self.assertRaises(ValueError):
            feature_row([1.0] * 10, dates[10])
        with self.assertRaises(ValueError):
            feature_row([float("nan")] * 28, dates[28])


class TestModels(unittest.TestCase):
    def test_solve_linear_known_system(self):
        x = solve_linear([[2.0, 1.0], [1.0, 3.0]], [5.0, 10.0])
        self.assertAlmostEqual(x[0], 1.0)
        self.assertAlmostEqual(x[1], 3.0)
        with self.assertRaises(ValueError):
            solve_linear([[1.0, 2.0], [2.0, 4.0]], [1.0, 2.0])

    def test_ridge_recovers_linear_signal_and_shrinks(self):
        rng = random.Random(0)
        X = [[rng.gauss(0, 1), rng.gauss(0, 1)] for _ in range(300)]
        y = [3.0 + 2.0 * r[0] - 5.0 * r[1] for r in X]
        model = RidgeRegressor(alpha=0.01).fit(X, y)
        self.assertLess(rmse(y, model.predict(X)), 0.05)
        shrunk = RidgeRegressor(alpha=10000.0).fit(X, y)
        self.assertLess(sum(abs(c) for c in shrunk.coef_),
                        sum(abs(c) for c in model.coef_))

    def test_ridge_scaler_uses_training_rows_only(self):
        X = [[float(i)] for i in range(50)]
        y = [2.0 * i for i in range(50)]
        model = RidgeRegressor(alpha=1.0).fit(X, y)
        self.assertAlmostEqual(model.feature_means_[0], 24.5)
        self.assertAlmostEqual(model.y_mean_, 49.0)

    def test_gbstumps_learns_step_function(self):
        rng = random.Random(1)
        X = [[rng.uniform(-2, 2), rng.gauss(0, 1)] for _ in range(400)]
        y = [(10.0 if r[0] > 0 else -10.0) + rng.gauss(0, 0.5) for r in X]
        model = GradientBoostedStumps(n_estimators=50, learning_rate=0.3,
                                      min_leaf=10).fit(X, y)
        self.assertLess(rmse(y, model.predict(X)), 2.0)
        importance = model.intrinsic_importance(["signal", "noise"])
        self.assertEqual(importance[0]["feature"], "signal")
        self.assertGreater(importance[0]["importance"], 0.9)

    def test_gbstumps_deterministic(self):
        d = generate_daily_demand(seed=7)
        X, y, _, anchors = build_dataset(d["values"], d["dates"])
        dev = [a - b for a, b in zip(y, anchors)]
        a = GradientBoostedStumps(n_estimators=30).fit(X[:150], dev[:150])
        b = GradientBoostedStumps(n_estimators=30).fit(X[:150], dev[:150])
        self.assertEqual(a.predict(X[150:180]), b.predict(X[150:180]))

    def test_seasonal_naive_and_metrics(self):
        self.assertEqual(SeasonalNaive(7).predict_from_history(
            [float(i) for i in range(14)]), 7.0)
        self.assertAlmostEqual(mae([1, 2], [1, 4]), 1.0)
        self.assertAlmostEqual(rmse([1, 2], [1, 4]), 2 ** 0.5)
        self.assertAlmostEqual(smape([100.0], [110.0]), 10.0 / 105.0)
        self.assertAlmostEqual(r2([1, 2, 3], [1, 2, 3]), 1.0)


class TestForecastEvaluation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.d = generate_daily_demand(n_days=364, seed=42)
        cls.results = compare_models(cls.d["values"], cls.d["dates"])

    def test_folds_are_chronological_without_overlap(self):
        for result in self.results.values():
            self.assertEqual(len(result["folds"]), 7)
            for fold in result["folds"]:
                self.assertLess(fold["fit_target_range"][1],
                                fold["calibration_target_range"][0])
                self.assertLess(fold["calibration_target_range"][1],
                                fold["test_target_range"][0])

    def test_ml_beats_seasonal_naive_walk_forward(self):
        naive = self.results["seasonal_naive"]["metrics"]
        for kind in ("ridge", "gbstumps"):
            metrics = self.results[kind]["metrics"]
            self.assertLess(metrics["mae"], naive["mae"], kind)
            self.assertLess(metrics["rmse"], naive["rmse"], kind)

    def test_conformal_coverage_near_nominal(self):
        for kind, result in self.results.items():
            self.assertGreaterEqual(result["interval_coverage"], 0.80, kind)
            self.assertLessEqual(result["interval_coverage"], 0.99, kind)
            self.assertGreater(result["mean_interval_width"], 0)

    def test_conformal_quantile_finite_sample_correction(self):
        # n=9, alpha=0.1 -> rank ceil(10*0.9)=9 -> max |residual|
        self.assertEqual(conformal_quantile(list(range(1, 10)), 0.1), 9)
        # n=99, alpha=0.1 -> rank ceil(100*0.9)=90
        self.assertEqual(conformal_quantile(list(range(1, 100)), 0.1), 90)
        with self.assertRaises(ValueError):
            conformal_quantile([], 0.1)

    def test_residual_drift_and_ks(self):
        self.assertAlmostEqual(ks_statistic([1, 2, 3], [1, 2, 3]), 0.0)
        self.assertAlmostEqual(ks_statistic([1, 1, 1], [2, 2, 2]), 1.0)
        drift = residual_drift([0.0] * 28 + [10.0] * 28)
        self.assertAlmostEqual(drift["first_half_mae"], 0.0)
        self.assertAlmostEqual(drift["second_half_mae"], 10.0)
        self.assertAlmostEqual(drift["ks_statistic_halves"], 1.0)
        with self.assertRaises(ValueError):
            residual_drift([1.0] * 10)

    def test_permutation_importance_finds_signal(self):
        rng = random.Random(2)
        X = [[rng.gauss(0, 1), rng.gauss(0, 1)] for _ in range(200)]
        y = [5.0 * r[0] + rng.gauss(0, 0.1) for r in X]
        model = RidgeRegressor(alpha=1.0).fit(X, y)
        result = permutation_importance(model, X, y,
                                        feature_names=["signal", "noise"],
                                        n_repeats=3)
        self.assertEqual(result["features"][0]["feature"], "signal")
        self.assertGreater(result["features"][0]["rmse_increase_mean"], 1.0)


class TestArtifactAndCli(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.d = generate_daily_demand(n_days=364, seed=42)

    def test_artifact_roundtrip_identical_predictions(self):
        for kind in ("ridge", "gbstumps"):
            artifact = train_final(self.d["values"], self.d["dates"], kind=kind)
            with tempfile.TemporaryDirectory() as tmp:
                path = str(pathlib.Path(tmp) / "model.json")
                save_artifact(artifact, path)
                loaded = load_artifact(path)
            before = predict_next(artifact, self.d["values"], self.d["dates"],
                                  horizon=7)
            after = predict_next(loaded, self.d["values"], self.d["dates"],
                                 horizon=7)
            self.assertEqual(before, after, kind)
            for step, fc in enumerate(after, start=1):
                self.assertLess(fc["lower"], fc["prediction"])
                self.assertGreater(fc["upper"], fc["prediction"])
                self.assertEqual(fc["step"], step)
            self.assertIn("split-conformal", after[0]["interval_basis"])
            self.assertIn("heuristic", after[1]["interval_basis"])

    def test_artifact_rejects_wrong_schema(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = pathlib.Path(tmp) / "bad.json"
            path.write_text(json.dumps({"schema": "nope"}), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_artifact(str(path))

    def test_predict_next_validation(self):
        artifact = train_final(self.d["values"], self.d["dates"], kind="ridge")
        with self.assertRaises(ValueError):
            predict_next(artifact, self.d["values"][:10], self.d["dates"][:10])
        with self.assertRaises(ValueError):
            predict_next(artifact, self.d["values"], self.d["dates"], horizon=0)
        with self.assertRaises(ValueError):
            train_final(self.d["values"], self.d["dates"], kind="seasonal_naive")

    def test_cli_train_then_predict(self):
        with tempfile.TemporaryDirectory() as tmp:
            model_path = str(pathlib.Path(tmp) / "model.json")
            history_path = pathlib.Path(tmp) / "history.csv"
            with open(history_path, "w", newline="", encoding="utf-8") as fh:
                writer = csv.writer(fh)
                writer.writerow(["date", "value"])
                for dt, v in zip(self.d["dates"], self.d["values"]):
                    writer.writerow([dt.isoformat(), v])
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(cli_main(["train", "--model", "ridge",
                                           "--out", model_path]), 0)
                self.assertTrue(pathlib.Path(model_path).exists())
                self.assertEqual(cli_main(["predict", "--model", model_path,
                                           "--input", str(history_path),
                                           "--horizon", "3"]), 0)
            # bad input is a clean error code, not a traceback
            with contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(cli_main(
                    ["predict", "--model", model_path,
                     "--input", str(pathlib.Path(tmp) / "missing.csv")]), 2)


if __name__ == "__main__":
    unittest.main()
