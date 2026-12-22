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
if __name__=="__main__": main()
