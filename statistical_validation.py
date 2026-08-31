from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from data_pipeline import load_config
from mmc_dstatcom_env import Scenario
from ppo_controller import train_ppo
from baseline_controllers import PIController,MDNSOGIStyleController,evaluate_controller
from experiment_suite import evaluate_policy

METRICS=["mean_thd_pct","rms_voltage_error_pct","mean_abs_q_error_pu","rpca_pct_proxy","mean_power_factor","mean_control_effort"]
def bootstrap_ci(x,n=2000,seed=42):
    x=np.asarray(x,float); rng=np.random.default_rng(seed); means=rng.choice(x,(n,len(x)),replace=True).mean(1); return float(np.quantile(means,.025)),float(np.quantile(means,.975))
def paired(a,b):
    d=np.asarray(a)-np.asarray(b); sd=d.std(ddof=1) if len(d)>1 else np.nan; out=dict(paired_mean_difference=float(d.mean()),cohens_dz=float(d.mean()/sd) if np.isfinite(sd) and sd>1e-12 else 0.)
    try:
        from scipy.stats import ttest_rel; t,p=ttest_rel(a,b); out|={"paired_t":float(t),"paired_p":float(p)}
    except Exception: out|={"paired_t":None,"paired_p":None}
    return out
def run_validation(cfg,quick=False):
    seeds=cfg["evaluation"]["repeated_seeds"][:3] if quick else cfg["evaluation"]["repeated_seeds"]; model,_=train_ppo(cfg,quick,"ppo_stats_temp",seeds[0]); rows=[]
    for s in seeds:
        sc=Scenario(seed=s,sag_depth=.2,harmonic_thd_add_pct=7,load_step_pu=.25,pv_drop_fraction=.35)
        for c in [PIController(dt=cfg["grid"]["control_dt_s"]),MDNSOGIStyleController(cfg["grid"]["control_dt_s"])]: rows.append(evaluate_controller(cfg,c,sc,s)|{"seed":s})
        rows.append(evaluate_policy(cfg,model,"PPO",sc,s)|{"seed":s})
    raw=pd.DataFrame(rows); summary=[]; nb=400 if quick else cfg["evaluation"]["bootstrap_samples"]
    for name,g in raw.groupby("controller"):
        for metric in METRICS:
            x=g[metric].to_numpy(); lo,hi=bootstrap_ci(x,nb,cfg["project"]["seed"]); summary.append(dict(controller=name,metric=metric,mean=float(x.mean()),std=float(x.std(ddof=1)) if len(x)>1 else 0,median=float(np.median(x)),ci95_low=lo,ci95_high=hi,n=len(x)))
    ppo=raw[raw.controller=="PPO"].set_index("seed")
    for comp in sorted(set(raw.controller)-{"PPO"}):
        c=raw[raw.controller==comp].set_index("seed"); ids=sorted(set(ppo.index)&set(c.index))
        for metric in METRICS: summary.append(dict(controller=f"PPO_vs_{comp}",metric=metric,n=len(ids),**paired(ppo.loc[ids,metric].to_numpy(),c.loc[ids,metric].to_numpy())))
    Path("ppo_stats_temp.zip").unlink(missing_ok=True); return raw,pd.DataFrame(summary)
def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--config",default="config.yaml"); ap.add_argument("--quick",action="store_true"); ap.add_argument("--raw-output",default="repeated_trials.csv"); ap.add_argument("--summary-output",default="statistical_summary.csv"); a=ap.parse_args(); raw,s=run_validation(load_config(a.config),a.quick); raw.to_csv(a.raw_output,index=False); s.to_csv(a.summary_output,index=False); print(s.to_string(index=False))
if __name__=="__main__":main()
