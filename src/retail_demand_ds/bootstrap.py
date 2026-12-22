"""Percentile bootstrap helpers (seeded, deterministic)."""
from __future__ import annotations
import math, random

def percentile(sorted_vals,q):
    pos=q*(len(sorted_vals)-1); lo=int(math.floor(pos)); hi=min(lo+1,len(sorted_vals)-1)
    return sorted_vals[lo]+(sorted_vals[hi]-sorted_vals[lo])*(pos-lo)

def bootstrap_mean_ci(values,n_boot=2000,seed=7,level=0.95):
    rng=random.Random(seed); n=len(values); stats=[]
    for _ in range(n_boot):
        stats.append(sum(values[rng.randrange(n)] for _ in range(n))/n)
    stats.sort(); a=(1-level)/2
    return percentile(stats,a),percentile(stats,1-a)
