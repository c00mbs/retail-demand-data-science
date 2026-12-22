"""Difference-in-differences from scratch, with the checks that make it honest.

Estimate: (treated post-pre) - (control post-pre), computed from unit-level
pre/post means so inference is at the unit (store) level, not the
store-week level — treating weeks as independent would understate the SE.
Uncertainty: Welch-style SE on unit-level changes + a unit-resampling
bootstrap CI. Falsification: (a) placebo timing — pretend treatment started
midway through the pre-period, where the true effect is zero by construction;
(b) permutation placebo — shuffle treatment labels across stores and ask how
often a fake effect at least this large appears. DiD identifies a causal
effect only under parallel trends + no anticipation + no spillover; the
placebos probe, but cannot prove, those assumptions.
"""
from __future__ import annotations
import math, random
from .bootstrap import percentile

def unit_changes(panel,pre_weeks,post_weeks):
    """{store: (treated, mean(post)-mean(pre))} for the given week windows."""
    by={}
    for row in panel:
        by.setdefault(row["store"],{"treated":row["treated"],"pre":[],"post":[]})
        if row["week"] in pre_weeks: by[row["store"]]["pre"].append(row["units"])
        if row["week"] in post_weeks: by[row["store"]]["post"].append(row["units"])
    out={}
    for store,d in by.items():
        if d["pre"] and d["post"]:
            out[store]=(d["treated"],sum(d["post"])/len(d["post"])-sum(d["pre"])/len(d["pre"]))
    return out

def _estimate_from_changes(changes):
    t=[c for tr,c in changes.values() if tr==1]
    c=[c for tr,c in changes.values() if tr==0]
    if len(t)<2 or len(c)<2: raise ValueError("need >=2 units per group")
    est=sum(t)/len(t)-sum(c)/len(c)
    def var(v):
        m=sum(v)/len(v); return sum((x-m)**2 for x in v)/(len(v)-1)
    se=math.sqrt(var(t)/len(t)+var(c)/len(c))
    return est,se,len(t),len(c)

def difference_in_differences(panel,n_pre):
    weeks=sorted({r["week"] for r in panel})
    pre={w for w in weeks if w<n_pre}; post={w for w in weeks if w>=n_pre}
    changes=unit_changes(panel,pre,post)
    est,se,nt,nc=_estimate_from_changes(changes)
    return {"estimate":est,"se":se,"t_stat":est/se if se else float("inf"),
            "n_treated":nt,"n_control":nc,
            "ci95_normal":(est-1.96*se,est+1.96*se)}

def bootstrap_did_ci(panel,n_pre,n_boot=2000,seed=7,level=0.95):
    """Resample stores (with their changes) within the pooled sample."""
    weeks=sorted({r["week"] for r in panel})
    changes=list(unit_changes(panel,{w for w in weeks if w<n_pre},
                              {w for w in weeks if w>=n_pre}).values())
    rng=random.Random(seed); stats=[]
    for _ in range(n_boot):
        sample=[changes[rng.randrange(len(changes))] for _ in range(len(changes))]
        t=[c for tr,c in sample if tr==1]; c=[c for tr,c in sample if tr==0]
        if len(t)>=2 and len(c)>=2:
            stats.append(sum(t)/len(t)-sum(c)/len(c))
    stats.sort(); a=(1-level)/2
    return percentile(stats,a),percentile(stats,1-a)

def placebo_timing(panel,n_pre):
    """Fake cutoff halfway through the pre-period; true effect there is 0."""
    fake=n_pre//2
    if fake<1: raise ValueError("pre-period too short for placebo")
    pre_only=[r for r in panel if r["week"]<n_pre]
    return difference_in_differences(pre_only,fake)

def permutation_placebo(panel,n_pre,n_perm=1000,seed=11):
    """Shuffle treated labels across stores; p = share of |fake| >= |actual|."""
    weeks=sorted({r["week"] for r in panel})
    changes=unit_changes(panel,{w for w in weeks if w<n_pre},
                         {w for w in weeks if w>=n_pre})
    actual,_,_,_=_estimate_from_changes(changes)
    stores=list(changes); labels=[changes[s][0] for s in stores]
    vals=[changes[s][1] for s in stores]
    rng=random.Random(seed); extreme=0
    for _ in range(n_perm):
        perm=labels[:]; rng.shuffle(perm)
        t=[v for lab,v in zip(perm,vals) if lab==1]
        c=[v for lab,v in zip(perm,vals) if lab==0]
        if abs(sum(t)/len(t)-sum(c)/len(c))>=abs(actual): extreme+=1
    return {"actual":actual,"p_value":(extreme+1)/(n_perm+1),"n_perm":n_perm}
