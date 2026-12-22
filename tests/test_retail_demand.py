import pathlib, sys, unittest
from datetime import date, timedelta
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[1]/"src"))
from retail_demand_ds.data import generate_daily_demand, generate_did_panel
from retail_demand_ds.decomposition import decompose, trend_slope
from retail_demand_ds.anomaly import mad_anomalies, cusum_alarms, precision_recall, median, mad
from retail_demand_ds.did import difference_in_differences, placebo_timing, permutation_placebo, bootstrap_did_ci
from retail_demand_ds.quality import check_series
from retail_demand_ds.config import validate_config
from retail_demand_ds.bootstrap import bootstrap_mean_ci

class TestDecomposition(unittest.TestCase):
    def test_reconstruction_exact_and_seasonal_sums_zero(self):
        d=generate_daily_demand(seed=42); dec=decompose(d["values"],period=7)
        self.assertLess(dec.reconstruction_error(d["values"]),1e-9)
        self.assertAlmostEqual(sum(dec.seasonal_indices),0.0,places=9)
    def test_recovers_weekly_pattern_and_slope(self):
        d=generate_daily_demand(seed=42); dec=decompose(d["values"],period=7)
        self.assertEqual(max(range(7),key=lambda i:dec.seasonal_indices[i]),5)  # Saturday peak
        # slope recovery is checked without the annual wave, which otherwise
        # aliases into a linear fit of the trend over a single year
        d2=generate_daily_demand(seed=42,n_anomalies=0,annual_amplitude=0.0)
        dec2=decompose(d2["values"],period=7)
        self.assertAlmostEqual(trend_slope(dec2.trend),0.35,delta=0.1)
    def test_edges_are_none_not_invented(self):
        dec=decompose([float(i%7+10) for i in range(70)],period=7)
        self.assertIsNone(dec.trend[0]); self.assertIsNone(dec.residual[-1])
    def test_rejects_missing_and_short(self):
        with self.assertRaises(ValueError): decompose([1.0,None]*20,period=7)
        with self.assertRaises(ValueError): decompose([1.0]*10,period=7)

class TestAnomaly(unittest.TestCase):
    def test_median_mad_known(self):
        self.assertEqual(median([1,3,2]),2); self.assertEqual(mad([1,2,3,4,100]),1)
    def test_detects_injected_spikes(self):
        d=generate_daily_demand(seed=42); dec=decompose(d["values"],period=7)
        pr=precision_recall(mad_anomalies(dec.residual,3.5),d["anomaly_indices"])
        self.assertGreaterEqual(pr["recall"],0.75)
        self.assertGreaterEqual(pr["precision"],0.6)
    def test_cusum_catches_level_shift(self):
        vals=[0.0,0.4,-0.3,0.2,-0.1]*10+[3.0]*20
        alarms=cusum_alarms(vals)
        self.assertTrue(any(a>=50 for a in alarms))
    def test_precision_recall_math(self):
        pr=precision_recall([1,2,3],[2,3,4])
        self.assertEqual((pr["tp"],pr["fp"],pr["fn"]),(2,1,1))
        self.assertAlmostEqual(pr["precision"],2/3)

class TestDiD(unittest.TestCase):
    def test_recovers_known_effect(self):
        p=generate_did_panel(effect=12.0,seed=42)
        r=difference_in_differences(p["panel"],8)
        self.assertAlmostEqual(r["estimate"],12.0,delta=3*r["se"])
        self.assertEqual((r["n_treated"],r["n_control"]),(20,20))
    def test_null_effect_near_zero(self):
        p=generate_did_panel(effect=0.0,seed=42)
        r=difference_in_differences(p["panel"],8)
        self.assertLess(abs(r["estimate"]),3*r["se"])
    def test_placebo_timing_small_vs_effect(self):
        p=generate_did_panel(effect=12.0,seed=42)
        self.assertLess(abs(placebo_timing(p["panel"],8)["estimate"]),6.0)
    def test_permutation_p_small_for_real_effect(self):
        p=generate_did_panel(effect=12.0,seed=42)
        self.assertLess(permutation_placebo(p["panel"],8,n_perm=500)["p_value"],0.05)
    def test_bootstrap_ci_brackets_estimate(self):
        p=generate_did_panel(effect=12.0,seed=42)
        r=difference_in_differences(p["panel"],8)
        lo,hi=bootstrap_did_ci(p["panel"],8,n_boot=500)
        self.assertLess(lo,r["estimate"]); self.assertGreater(hi,r["estimate"])

class TestQualityConfigBootstrap(unittest.TestCase):
    def test_clean_series_ok(self):
        d=generate_daily_demand(seed=42)
        self.assertTrue(check_series(d["dates"],d["values"])["ok"])
    def test_catches_corruption(self):
        dates=[date(2025,1,1)+timedelta(days=i) for i in range(10)]
        values=[10.0]*10; values[3]=None; values[4]=-1; dates[6]=dates[5]
        q=check_series(dates,values)
        self.assertFalse(q["ok"]); self.assertEqual(q["missing_idx"],[3])
        self.assertEqual(q["negative_idx"],[4]); self.assertTrue(q["duplicate_idx"])
    def test_config_validation(self):
        self.assertEqual(validate_config({"period":14}).period,14)
        with self.assertRaises(ValueError): validate_config({"nope":1})
        with self.assertRaises(ValueError): validate_config({"n_stores":41})
        with self.assertRaises(ValueError): validate_config({"mad_threshold":0.5})
    def test_bootstrap_mean_ci(self):
        lo,hi=bootstrap_mean_ci([float(i) for i in range(100)],n_boot=500)
        self.assertLess(lo,49.5); self.assertGreater(hi,49.5)
    def test_data_deterministic(self):
        a=generate_daily_demand(seed=3); b=generate_daily_demand(seed=3)
        self.assertEqual(a["values"],b["values"])
        self.assertEqual(a["anomaly_indices"],b["anomaly_indices"])
if __name__=="__main__": unittest.main()
