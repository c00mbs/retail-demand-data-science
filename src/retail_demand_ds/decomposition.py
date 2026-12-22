"""Classical additive time-series decomposition, from scratch.

Trend: centred moving average of length ``period`` (2xMA for even periods so
the window stays centred). Seasonal: mean detrended value per phase,
normalised to sum to zero over one period. Residual: what is left.
Trend/residual are None at the edges where the centred window does not fit —
reported honestly rather than extrapolated silently. Reconstruction
(trend+seasonal+residual) equals the original exactly wherever trend exists;
the interesting error is how much variance the residual still holds.
"""
from __future__ import annotations
from dataclasses import dataclass

@dataclass
class Decomposition:
    trend:list; seasonal:list; residual:list; seasonal_indices:list; period:int
    def reconstruction_error(self,values):
        errs=[abs(values[t]-(self.trend[t]+self.seasonal[t]+self.residual[t]))
              for t in range(len(values)) if self.trend[t] is not None]
        return max(errs) if errs else float("nan")
    def residual_sd(self):
        r=[v for v in self.residual if v is not None]
        m=sum(r)/len(r)
        return (sum((v-m)**2 for v in r)/len(r))**0.5

def _centred_ma(values,period):
    n=len(values); trend=[None]*n
    if period%2==1:
        h=period//2
        for t in range(h,n-h):
            trend[t]=sum(values[t-h:t+h+1])/period
    else:
        h=period//2
        for t in range(h,n-h):
            window=values[t-h:t+h+1]
            trend[t]=(sum(window)-0.5*window[0]-0.5*window[-1])/period
    return trend

def decompose(values,period=7):
    if period<2: raise ValueError("period must be >= 2")
    if len(values)<2*period: raise ValueError("need at least 2 full periods")
    if any(v is None for v in values): raise ValueError("decompose() needs complete data; run quality checks first")
    trend=_centred_ma(values,period)
    detrended=[(values[t]-trend[t]) if trend[t] is not None else None for t in range(len(values))]
    indices=[]
    for phase in range(period):
        vals=[detrended[t] for t in range(phase,len(values),period) if detrended[t] is not None]
        indices.append(sum(vals)/len(vals))
    offset=sum(indices)/period
    indices=[v-offset for v in indices]
    seasonal=[indices[t%period] for t in range(len(values))]
    residual=[(values[t]-trend[t]-seasonal[t]) if trend[t] is not None else None
              for t in range(len(values))]
    return Decomposition(trend,seasonal,residual,indices,period)

def trend_slope(trend):
    """Least-squares slope of the defined trend points (units per step)."""
    pts=[(t,v) for t,v in enumerate(trend) if v is not None]
    n=len(pts); mt=sum(p[0] for p in pts)/n; mv=sum(p[1] for p in pts)/n
    den=sum((p[0]-mt)**2 for p in pts)
    return sum((p[0]-mt)*(p[1]-mv) for p in pts)/den if den else 0.0
