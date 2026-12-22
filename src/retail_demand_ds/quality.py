"""Data-quality checks for a daily demand series. Reports facts (counts,
indices, gaps) and an issues list; it does not silently fix anything.
A series that fails here should not be decomposed or modelled until the
cause is understood — missing days and duplicates distort seasonality."""
from __future__ import annotations
import math
from datetime import timedelta

def check_series(dates,values,allow_negative=False):
    if len(dates)!=len(values): raise ValueError("dates/values length mismatch")
    issues=[]
    missing=[i for i,v in enumerate(values) if v is None]
    non_finite=[i for i,v in enumerate(values)
                if v is not None and (not isinstance(v,(int,float)) or not math.isfinite(v))]
    negative=[i for i,v in enumerate(values)
              if isinstance(v,(int,float)) and math.isfinite(v) and v<0]
    seen={}; duplicates=[]
    for i,d in enumerate(dates):
        if d in seen: duplicates.append(i)
        seen[d]=i
    gaps=[]
    for i in range(1,len(dates)):
        delta=(dates[i]-dates[i-1]).days
        if delta!=1: gaps.append({"index":i,"days":delta})
    out_of_order=[i for i in range(1,len(dates)) if dates[i]<=dates[i-1]]
    # longest run of identical values (stuck sensor / copy-forward smell)
    longest=run=1
    for i in range(1,len(values)):
        run=run+1 if values[i]==values[i-1] and values[i] is not None else 1
        longest=max(longest,run)
    if missing: issues.append(f"{len(missing)} missing values")
    if non_finite: issues.append(f"{len(non_finite)} non-finite/non-numeric values")
    if negative and not allow_negative: issues.append(f"{len(negative)} negative values")
    if duplicates: issues.append(f"{len(duplicates)} duplicate dates")
    if gaps: issues.append(f"{len(gaps)} date gaps/irregular steps")
    if out_of_order: issues.append(f"{len(out_of_order)} out-of-order dates")
    if longest>=7: issues.append(f"identical-value run of length {longest}")
    present=[v for v in values if isinstance(v,(int,float)) and math.isfinite(v)]
    return {"n":len(values),"n_present":len(present),"missing_idx":missing,
            "non_finite_idx":non_finite,"negative_idx":negative,
            "duplicate_idx":duplicates,"gaps":gaps,"out_of_order_idx":out_of_order,
            "longest_identical_run":longest,
            "min":min(present) if present else None,
            "max":max(present) if present else None,
            "mean":sum(present)/len(present) if present else None,
            "issues":issues,"ok":not issues}
