"""Robust anomaly detection, two complementary detectors.

1. Median/MAD modified z-scores (Iglewicz-Hoaglin): z = 0.6745*(x-median)/MAD,
   flag |z| > threshold (default 3.5). Median/MAD resist the anomalies
   themselves, unlike mean/SD which the spikes inflate. Best for point spikes.
2. CUSUM on standardised values: accumulates small persistent shifts that no
   single point would flag. Best for level shifts; expected to also fire
   after large spikes, which the eval reports separately rather than hiding.
Applied to decomposition residuals, so weekly seasonality is not "anomalous".
"""
from __future__ import annotations

def median(vals):
    s=sorted(vals); n=len(s)
    return s[n//2] if n%2 else (s[n//2-1]+s[n//2])/2

def mad(vals,med=None):
    med=median(vals) if med is None else med
    return median([abs(v-med) for v in vals])

def modified_zscores(values):
    """values may contain None (edges); z is None there."""
    present=[v for v in values if v is not None]
    med=median(present); m=mad(present,med)
    if m==0: raise ValueError("MAD is zero; series too constant for MAD scoring")
    return [None if v is None else 0.6745*(v-med)/m for v in values]

def mad_anomalies(values,threshold=3.5):
    return [i for i,z in enumerate(modified_zscores(values))
            if z is not None and abs(z)>threshold]

def cusum_alarms(values,k=0.5,h=5.0):
    """Two-sided CUSUM. Standardisation uses median and 1.4826*MAD (a robust
    SD estimate). Alarm index recorded when either side exceeds h, then that
    side resets to 0 so one shift does not alarm forever."""
    present=[v for v in values if v is not None]
    med=median(present); sd=1.4826*mad(present,med)
    if sd==0: raise ValueError("robust SD is zero")
    s_pos=s_neg=0.0; alarms=[]
    for i,v in enumerate(values):
        if v is None: continue
        z=(v-med)/sd
        s_pos=max(0.0,s_pos+z-k); s_neg=min(0.0,s_neg+z+k)
        if s_pos>h or s_neg<-h:
            alarms.append(i)
            if s_pos>h: s_pos=0.0
            if s_neg<-h: s_neg=0.0
    return alarms

def precision_recall(flagged,truth):
    f,t=set(flagged),set(truth)
    tp=len(f&t)
    precision=tp/len(f) if f else 0.0
    recall=tp/len(t) if t else 0.0
    f1=2*precision*recall/(precision+recall) if precision+recall else 0.0
    return {"tp":tp,"fp":len(f-t),"fn":len(t-f),
            "precision":precision,"recall":recall,"f1":f1}
