from __future__ import annotations
import argparse, hashlib, json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional, Tuple
import numpy as np
import pandas as pd
import yaml

DEFAULT_REQUIRED = ["timestamp","pv_power_kw","irradiance_wm2","temperature_c","vrms_pu","thd_pct","q_error_pu","load_pu"]

@dataclass
class Standardizer:
    mean: np.ndarray
    scale: np.ndarray
    def transform(self, x): return (x-self.mean)/self.scale
    def inverse_transform(self, x): return x*self.scale+self.mean

def load_config(path="config.yaml"):
    with open(path,"r",encoding="utf-8") as f: return yaml.safe_load(f)

def sha256_file(path):
    h=hashlib.sha256()
    with open(path,"rb") as f:
        for c in iter(lambda:f.read(1024*1024),b""): h.update(c)
    return h.hexdigest()

def validate_dataframe(df:pd.DataFrame, required:Optional[Iterable[str]]=None)->pd.DataFrame:
    req=list(required or DEFAULT_REQUIRED); missing=[c for c in req if c not in df.columns]
    if missing: raise ValueError("Missing required columns: "+", ".join(missing))
    out=df.copy()
    if not np.issubdtype(out.timestamp.dtype,np.number):
        ts=pd.to_datetime(out.timestamp,errors="coerce",utc=True)
        if ts.isna().any(): raise ValueError("timestamp contains unparseable values")
        out["timestamp"]=(ts.astype("int64")/1e9).astype(float)
    for c in out.columns:
        if c not in ("timestamp","data_source"): out[c]=pd.to_numeric(out[c],errors="coerce")
    numeric=[c for c in out.columns if c not in ("timestamp","data_source")]
    if out[numeric].isna().any().any(): raise ValueError("Dataset contains missing/non-numeric values")
    out=out.sort_values("timestamp").drop_duplicates("timestamp").reset_index(drop=True)
    if len(out)<200: raise ValueError("Dataset is too short for time-series evaluation")
    return out

def load_paper_csv(path,cfg):
    return validate_dataframe(pd.read_csv(path),cfg["data"].get("required_columns",DEFAULT_REQUIRED))

def _pulse(t,start,duration,smooth=.05):
    a=1/(1+np.exp(-(t-start)/max(smooth,1e-4))); b=1/(1+np.exp(-(t-start-duration)/max(smooth,1e-4)))
    return np.clip(a-b,0,1)

def generate_demo_data(cfg,n_samples=None,seed=None):
    """Deterministic synthetic stress data. Never presented as original experimental data."""
    seed=int(cfg["project"]["seed"] if seed is None else seed); rng=np.random.default_rng(seed)
    n=int(n_samples or cfg["data"]["target_samples"]); dt=float(cfg["data"]["sample_interval_s"]); t=np.arange(n)*dt
    pv=cfg["pv"]; g=cfg["grid"]
    daylight=np.maximum(0,np.sin(2*np.pi*((t%86400)/86400-.25)))
    clouds=.06*np.sin(2*np.pi*t/900)+.035*np.sin(2*np.pi*t/257)+rng.normal(0,.018,n)
    irr=200+800*np.clip(daylight+clouds,0,1)
    for frac,depth,dur in [(0.22,.35,12),(0.51,.45,18),(0.78,.30,10)]: irr*=1-depth*_pulse(t,t[-1]*frac,dur)
    irr=np.clip(irr,pv["irradiance_min_wm2"],pv["irradiance_max_wm2"])
    temp=25+8*daylight+1.5*np.sin(2*np.pi*t/3600)+rng.normal(0,.25,n)
    pkw=pv["rated_power_kw"]*(irr/1000)*np.clip(1-.004*(temp-25),.8,1.05)+rng.normal(0,.10,n)
    pkw=np.clip(pkw,0,pv["rated_power_kw"]*1.02)
    load=.72+.15*np.sin(2*np.pi*t/1200)+.07*np.sin(2*np.pi*t/173)+rng.normal(0,.015,n)
    for frac,step in [(.35,.20),(.63,-.15),(.83,.18)]: load+=step*(t>=t[-1]*frac)
    load=np.clip(load,.35,1.35)
    q=.22*(load-.7)+.03*np.sin(2*np.pi*t/75)+rng.normal(0,.008,n)
    base=2.2+4*np.maximum(load-.65,0)+.8*np.abs(np.sin(2*np.pi*t/40)); h3=.25*base; h5=.48*base; h7=.27*base
    for frac,amp,dur in [(.28,5,20),(.58,7,15),(.88,4,18)]:
        e=_pulse(t,t[-1]*frac,dur); h3+=.30*amp*e; h5+=.45*amp*e; h7+=.25*amp*e
    thd=np.clip(np.sqrt(h3*h3+h5*h5+h7*h7)+rng.normal(0,.04,n),.1,18)
    vrms=1+.018*(pkw/pv["rated_power_kw"]-load)-.02*q
    for frac,depth,dur in [(.41,.20,1),(.72,.35,1.5)]: vrms-=depth*_pulse(t,t[-1]*frac,dur,.03)
    vrms=np.clip(vrms+rng.normal(0,cfg["disturbances"]["measurement_noise_std_pu"],n),.6,1.2)
    freq=g["frequency_hz"]+.15*np.sin(2*np.pi*t/600)+rng.normal(0,.01,n); i=int(.67*n); freq[i:]+=np.linspace(0,cfg["disturbances"]["frequency_drift_hz"],n-i)
    vdc=g["vdc_nominal_v"]*(1+.012*(pkw/pv["rated_power_kw"]-load))+rng.normal(0,1.2,n)
    pf=np.clip(1-.30*np.abs(q),.78,.9995)
    df=pd.DataFrame(dict(timestamp=t,pv_power_kw=pkw,irradiance_wm2=irr,temperature_c=temp,vrms_pu=vrms,thd_pct=thd,q_error_pu=q,load_pu=load,frequency_hz=freq,h3_pct=h3,h5_pct=h5,h7_pct=h7,vdc_v=vdc,power_factor=pf,data_source="synthetic_demo"))
    return validate_dataframe(df,cfg["data"]["required_columns"])

def chronological_split(df,cfg)->Tuple[pd.DataFrame,pd.DataFrame,pd.DataFrame]:
    a=float(cfg["data"]["train_fraction"]); b=float(cfg["data"]["val_fraction"]); n=len(df); i=int(n*a); j=int(n*(a+b))
    return df.iloc[:i].reset_index(drop=True),df.iloc[i:j].reset_index(drop=True),df.iloc[j:].reset_index(drop=True)

def fit_standardizer(x):
    m=x.mean(0); s=x.std(0); s=np.where(s<1e-8,1,s); return Standardizer(m.astype(np.float32),s.astype(np.float32))

def build_forecast_windows(df,lookback,horizon,features=None,targets=None):
    features=features or ["pv_power_kw","irradiance_wm2","temperature_c","vrms_pu","thd_pct","q_error_pu","load_pu"]
    targets=targets or ["pv_power_kw","vrms_pu","thd_pct","q_error_pu"]
    X=df[features].to_numpy(np.float32); Y=df[targets].to_numpy(np.float32); n=len(df)-lookback-horizon+1
    if n<=0: raise ValueError("Not enough rows for lookback+horizon")
    x=np.stack([X[i:i+lookback] for i in range(n)]); y=np.stack([Y[i+lookback:i+lookback+horizon] for i in range(n)])
    return x,y

def save_run_metadata(path,cfg,mode,data_path=None,extra=None):
    obj={"mode":mode,"project":cfg.get("project",{}),"data_path":data_path,"data_sha256":sha256_file(data_path) if data_path and Path(data_path).exists() else None,"extra":extra or {}}
    Path(path).write_text(json.dumps(obj,indent=2),encoding="utf-8")

def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--config",default="config.yaml"); ap.add_argument("--mode",choices=["demo","paper"],default="demo"); ap.add_argument("--data"); ap.add_argument("--output",default="demo_data.csv"); ap.add_argument("--samples",type=int); a=ap.parse_args(); cfg=load_config(a.config)
    if a.mode=="paper":
        if not a.data: raise SystemExit("--data required in paper mode")
        df=load_paper_csv(a.data,cfg)
    else: df=generate_demo_data(cfg,a.samples)
    df.to_csv(a.output,index=False); print(f"Wrote {len(df):,} rows to {a.output}")
if __name__=="__main__": main()
