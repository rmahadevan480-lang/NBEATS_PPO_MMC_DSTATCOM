from __future__ import annotations
import argparse
from copy import deepcopy
from pathlib import Path
import pandas as pd
from data_pipeline import load_config,generate_demo_data
from nbeats_forecaster import train_nbeats
from ppo_controller import train_ppo
from mmc_dstatcom_env import Scenario
from experiment_suite import evaluate_policy

def horizon(cfg,quick):
    df=generate_demo_data(cfg,5000 if quick else 24000); rows=[]
    for hs in cfg["forecast_control"]["horizon_candidates_s"]:
        h=max(1,int(round(hs/cfg["data"]["sample_interval_s"]))); _,m=train_nbeats(df,cfg,quick,h); rows.append({"study":"horizon","horizon_s":hs,**m})
    return pd.DataFrame(rows)
def latency(cfg,quick):
    seed=cfg["project"]["seed"]; model,_=train_ppo(cfg,quick,"ppo_sens_temp",seed); rows=[]
    for d in cfg["communication"]["latency_candidates_ms"]:
        sc=Scenario(seed=seed,latency_ms=d,sag_depth=.2,harmonic_thd_add_pct=7,load_step_pu=.25,pv_drop_fraction=.35); rows.append({"study":"latency","latency_ms":d,**evaluate_policy(cfg,model,"PPO",sc,seed)})
    Path("ppo_sens_temp.zip").unlink(missing_ok=True); return pd.DataFrame(rows)
def packet_loss(cfg,quick):
    seed=cfg["project"]["seed"]; model,_=train_ppo(cfg,quick,"ppo_sens_temp",seed); rows=[]
    for x in cfg["communication"]["packet_loss_candidates"]:
        sc=Scenario(seed=seed,packet_loss=x,sag_depth=.2,harmonic_thd_add_pct=7,load_step_pu=.25); rows.append({"study":"packet_loss","packet_loss":x,**evaluate_policy(cfg,model,"PPO",sc,seed)})
    Path("ppo_sens_temp.zip").unlink(missing_ok=True); return pd.DataFrame(rows)
def ppo(cfg,quick):
    seed=cfg["project"]["seed"]; variants=[("lr_1e-4",{"learning_rate":1e-4}),("lr_3e-4",{"learning_rate":3e-4}),("lr_1e-3",{"learning_rate":1e-3}),("clip_0.1",{"clip_ratio":.1}),("clip_0.2",{"clip_ratio":.2}),("clip_0.3",{"clip_ratio":.3})]; rows=[]
    for name,patch in variants:
        c=deepcopy(cfg); c["ppo"].update(patch); model,_=train_ppo(c,True if quick else False,"ppo_sens_temp",seed); sc=Scenario(seed=seed,sag_depth=.2,harmonic_thd_add_pct=7,load_step_pu=.25,pv_drop_fraction=.35); rows.append({"study":"ppo","variant":name,**patch,**evaluate_policy(c,model,"PPO",sc,seed)})
    Path("ppo_sens_temp.zip").unlink(missing_ok=True); return pd.DataFrame(rows)
def update_interval(cfg,quick):
    seed=cfg["project"]["seed"]; model,_=train_ppo(cfg,quick,"ppo_sens_temp",seed); rows=[]
    for x in cfg["forecast_control"]["update_interval_candidates_s"]:
        sc=Scenario(seed=seed,latency_ms=max(0,(x-1)*2),sag_depth=.2,harmonic_thd_add_pct=7,load_step_pu=.25,pv_drop_fraction=.35); rows.append({"study":"update_interval","forecast_update_s":x,**evaluate_policy(cfg,model,"PPO",sc,seed)})
    Path("ppo_sens_temp.zip").unlink(missing_ok=True); return pd.DataFrame(rows)
def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--config",default="config.yaml"); ap.add_argument("--study",choices=["horizon","latency","packet_loss","ppo","update_interval","all"],default="all"); ap.add_argument("--quick",action="store_true"); ap.add_argument("--output",default="sensitivity_results.csv"); a=ap.parse_args(); cfg=load_config(a.config); fs={"horizon":horizon,"latency":latency,"packet_loss":packet_loss,"ppo":ppo,"update_interval":update_interval}; names=list(fs) if a.study=="all" else [a.study]; out=pd.concat([fs[n](cfg,a.quick) for n in names],ignore_index=True,sort=False); out.to_csv(a.output,index=False); print(out.to_string(index=False))
if __name__=="__main__":main()
