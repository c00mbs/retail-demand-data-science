"""Evaluation harness. Deterministic (fixed seeds).
Ground truths are known because the data is synthetic: injected anomaly
indices, the true DiD effect, and exact decomposition reconstruction.
"""
import pathlib, sys
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[1]/"src"))
from retail_demand_ds.data import generate_daily_demand, generate_did_panel
from retail_demand_ds.decomposition import decompose, trend_slope
from retail_demand_ds.anomaly import mad_anomalies, cusum_alarms, precision_recall
from retail_demand_ds.did import (difference_in_differences, bootstrap_did_ci,
    placebo_timing, permutation_placebo)
from retail_demand_ds.quality import check_series
from retail_demand_ds.bootstrap import bootstrap_mean_ci
from retail_demand_ds.forecast import compare_models, residual_drift, train_final

def main():
    d=generate_daily_demand(n_days=364,seed=42)
    print("dataset: SYNTHETIC (fictional), 364 days, seed=42, 12 injected anomalies")
    q=check_series(d["dates"],d["values"])
    print(f"quality: ok={q['ok']} n={q['n']} missing={len(q['missing_idx'])} "
          f"duplicates={len(q['duplicate_idx'])} gaps={len(q['gaps'])} mean={q['mean']:.2f}")
    # quality checker must catch deliberately corrupted copy
    bad_values=d["values"][:]; bad_values[10]=None; bad_values[20]=-5
    bad_dates=d["dates"][:]; bad_dates[30]=bad_dates[29]
    qb=check_series(bad_dates,bad_values)
    print(f"quality on corrupted copy: ok={qb['ok']} issues={qb['issues']}")
    dec=decompose(d["values"],period=7)
    print(f"decomposition: max_reconstruction_error={dec.reconstruction_error(d['values']):.2e} "
          f"residual_sd={dec.residual_sd():.4f} trend_slope={trend_slope(dec.trend):.4f} (true 0.35)")
    print("seasonal indices (Mon..Sun):",[round(v,2) for v in dec.seasonal_indices])
    clean=decompose(d["clean"],period=7)
    print(f"decomposition on anomaly-free series: residual_sd={clean.residual_sd():.4f} "
          f"(vs {dec.residual_sd():.4f} with injected anomalies)")
    noann=generate_daily_demand(n_days=364,seed=42,n_anomalies=0,annual_amplitude=0.0)
    print(f"trend slope without annual wave: {trend_slope(decompose(noann['values'],7).trend):.4f} (true 0.35); "
          f"with annual wave the single-year slope is aliased, see docs")
    truth=d["anomaly_indices"]
    for label,flagged in (("mad",mad_anomalies(dec.residual,threshold=3.5)),
                          ("cusum",cusum_alarms(dec.residual)),
                          ("mad_or_cusum",sorted(set(mad_anomalies(dec.residual,3.5))|set(cusum_alarms(dec.residual))))):
        pr=precision_recall(flagged,truth)
        print(f"anomaly {label}: flagged={len(flagged)} tp={pr['tp']} fp={pr['fp']} fn={pr['fn']} "
              f"precision={pr['precision']:.4f} recall={pr['recall']:.4f} f1={pr['f1']:.4f}")
    for seed in (42,1,2,3):
        dd=generate_daily_demand(n_days=364,seed=seed)
        dec_s=decompose(dd["values"],period=7)
        pr=precision_recall(mad_anomalies(dec_s.residual,3.5),dd["anomaly_indices"])
        print(f"anomaly mad seed={seed}: precision={pr['precision']:.4f} recall={pr['recall']:.4f}")
    lo,hi=bootstrap_mean_ci(d["values"])
    print(f"mean daily demand={q['mean']:.2f} bootstrap 95% CI [{lo:.2f}, {hi:.2f}] "
          f"(note: iid bootstrap understates uncertainty under autocorrelation/seasonality)")
    p=generate_did_panel(n_stores=40,n_pre=8,n_post=8,effect=12.0,seed=42)
    r=difference_in_differences(p["panel"],8)
    blo,bhi=bootstrap_did_ci(p["panel"],8)
    pl=placebo_timing(p["panel"],8)
    perm=permutation_placebo(p["panel"],8)
    print(f"did: estimate={r['estimate']:.4f} true=12.0 error={r['estimate']-12.0:+.4f} "
          f"se={r['se']:.4f} t={r['t_stat']:.3f} ci95_normal=[{r['ci95_normal'][0]:.4f}, {r['ci95_normal'][1]:.4f}]")
    print(f"did bootstrap 95% CI: [{blo:.4f}, {bhi:.4f}]")
    print(f"did placebo timing (true 0): estimate={pl['estimate']:.4f} se={pl['se']:.4f}")
    print(f"did permutation placebo: p={perm['p_value']:.4f} n_perm={perm['n_perm']}")
    for seed in (1,2,3,4,5):
        pp=generate_did_panel(n_stores=40,n_pre=8,n_post=8,effect=12.0,seed=seed)
        rr=difference_in_differences(pp["panel"],8)
        print(f"did seed={seed}: estimate={rr['estimate']:.4f} error={rr['estimate']-12.0:+.4f}")
    null=generate_did_panel(n_stores=40,n_pre=8,n_post=8,effect=0.0,seed=42)
    rn=difference_in_differences(null["panel"],8)
    print(f"did null effect: estimate={rn['estimate']:.4f} (true 0) se={rn['se']:.4f}")
    # --- ML forecasting: walk-forward vs seasonal-naive, conformal, drift ---
    print("ml forecasting: expanding walk-forward (7 folds, min_train=182, "
          "fold=28d), one-step-ahead, fit<calibration<test in every fold, "
          "90% split-conformal intervals; hyperparameters fixed, not tuned "
          "on these folds")
    results=compare_models(d["values"],d["dates"])
    for kind,res in results.items():
        m=res["metrics"]; drift=residual_drift(res["residuals"])
        print(f"forecast {kind}: n={m['n']} mae={m['mae']:.4f} rmse={m['rmse']:.4f} "
              f"smape={m['smape']:.4f} r2={m['r2']:.4f} "
              f"coverage90={res['interval_coverage']:.4f} "
              f"mean_width={res['mean_interval_width']:.2f}")
        print(f"forecast {kind} residual drift: first_half_mae={drift['first_half_mae']:.2f} "
              f"second_half_mae={drift['second_half_mae']:.2f} "
              f"mean_shift={drift['mean_shift_pooled_sd']:+.3f} pooled SD "
              f"ks_halves={drift['ks_statistic_halves']:.4f} "
              f"window_mae={[round(v,1) for v in drift['window_mae']]}")
    for kind in ("ridge","gbstumps"):
        art=train_final(d["values"],d["dates"],kind=kind)
        cal=art["training"]["calibration_metrics"]
        top=art["permutation_importance_calibration"]["features"][:5]
        print(f"forecast {kind} final artifact: calibration n={cal['n']} "
              f"mae={cal['mae']:.4f} rmse={cal['rmse']:.4f} "
              f"conformal_half_width={art['conformal']['half_width']:.2f}")
        print(f"forecast {kind} permutation importance (calibration, RMSE increase): "
              + ", ".join(f"{f['feature']}={f['rmse_increase_mean']:.2f}" for f in top))
    for seed in (1,2,3):
        dd=generate_daily_demand(n_days=364,seed=seed)
        rr=compare_models(dd["values"],dd["dates"])
        print(f"forecast seed={seed}: " + " ".join(
            f"{kind}_mae={rr[kind]['metrics']['mae']:.2f}/rmse={rr[kind]['metrics']['rmse']:.2f}"
            f"/cov={rr[kind]['interval_coverage']:.3f}" for kind in rr))
if __name__=="__main__": main()
