"""Config loading with strict validation."""
from __future__ import annotations
import json
from dataclasses import dataclass, fields

@dataclass
class Config:
    period:int=7; mad_threshold:float=3.5; cusum_k:float=0.5; cusum_h:float=5.0
    n_days:int=364; n_stores:int=40; n_pre:int=8; n_post:int=8
    true_effect:float=12.0; seed:int=42

_RANGES={"period":(2,366),"mad_threshold":(1.0,20.0),"cusum_k":(0.0,5.0),
         "cusum_h":(0.5,50.0),"n_days":(70,10000),"n_stores":(4,1000),
         "n_pre":(2,104),"n_post":(1,104),"true_effect":(-1000,1000)}

def validate_config(raw):
    if not isinstance(raw,dict): raise ValueError("config must be a JSON object")
    known={f.name for f in fields(Config)}
    unknown=set(raw)-known
    if unknown: raise ValueError(f"unknown config keys: {sorted(unknown)}")
    cfg=Config(**raw)
    for key,(lo,hi) in _RANGES.items():
        v=getattr(cfg,key)
        if isinstance(v,bool) or not isinstance(v,(int,float)):
            raise ValueError(f"{key} must be numeric")
        if not lo<=v<=hi: raise ValueError(f"{key}={v} outside [{lo},{hi}]")
    if cfg.n_stores%2: raise ValueError("n_stores must be even")
    if isinstance(cfg.seed,bool) or not isinstance(cfg.seed,int):
        raise ValueError("seed must be an integer")
    return cfg

def load_config(path=None):
    if path is None: return Config()
    with open(path,encoding="utf-8") as fh: return validate_config(json.load(fh))
