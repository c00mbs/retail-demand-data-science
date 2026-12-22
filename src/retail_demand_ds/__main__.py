"""Demo: decomposition + anomalies + DiD + ML forecasting on synthetic data."""
import sys
from .config import load_config
from .data import generate_daily_demand, generate_did_panel
from .decomposition import decompose, trend_slope
from .anomaly import mad_anomalies, cusum_alarms, precision_recall
from .did import difference_in_differences, placebo_timing, permutation_placebo
from .quality import check_series
from .forecast import compare_models

def main(argv=None):
    cfg=load_config(argv[0] if argv else None)
    d=generate_daily_demand(n_days=cfg.n_days,seed=cfg.seed)
    q=check_series(d["dates"],d["values"])
    print("SYNTHETIC data only — not real store measurements.")
    print(f"quality ok={q['ok']} n={q['n']} mean={q['mean']:.1f} issues={q['issues']}")
    dec=decompose(d["values"],period=cfg.period)
    print(f"trend slope={trend_slope(dec.trend):.4f} units/day residual_sd={dec.residual_sd():.2f}")
    print("seasonal indices:",[round(v,1) for v in dec.seasonal_indices])
    flagged=mad_anomalies(dec.residual,threshold=cfg.mad_threshold)
    pr=precision_recall(flagged,d["anomaly_indices"])
    print(f"MAD anomalies flagged={len(flagged)} precision={pr['precision']:.3f} recall={pr['recall']:.3f}")
    print(f"CUSUM alarms={len(cusum_alarms(dec.residual,k=cfg.cusum_k,h=cfg.cusum_h))}")
    p=generate_did_panel(n_stores=cfg.n_stores,n_pre=cfg.n_pre,n_post=cfg.n_post,
                         effect=cfg.true_effect,seed=cfg.seed)
    r=difference_in_differences(p["panel"],cfg.n_pre)
    pl=placebo_timing(p["panel"],cfg.n_pre)
    perm=permutation_placebo(p["panel"],cfg.n_pre)
    print(f"DiD estimate={r['estimate']:.3f} (true {cfg.true_effect}) se={r['se']:.3f} "
          f"placebo_timing={pl['estimate']:.3f} permutation_p={perm['p_value']:.4f}")
    print("ML forecasting (walk-forward, one-step-ahead, 90% split-conformal):")
    for kind, res in compare_models(d["values"], d["dates"]).items():
        m = res["metrics"]
        print(f"  {kind}: MAE={m['mae']:.2f} RMSE={m['rmse']:.2f} "
              f"sMAPE={m['smape']:.4f} R2={m['r2']:.3f} "
              f"coverage={res['interval_coverage']:.3f} "
              f"mean_width={res['mean_interval_width']:.1f}")
    return 0
if __name__=="__main__":
    sys.exit(main(sys.argv[1:]))
