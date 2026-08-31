from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from data_pipeline import load_config
from mmc_dstatcom_env import MMCDSTATCOMEnv,Scenario
from ppo_controller import train_ppo
from baseline_controllers import (PIController,MDNSOGIStyleController,MPCApproxController,ForecastPIController,evaluate_controller,
    train_sac,SB3Controller,train_dqn,DQNController,train_lstm_baseline,LSTMAssistedController)

def settling_time(t,v,event,band,hold):
    m=t>=event; t=t[m]; v=v[m]
    if len(t)<2:return np.nan
    n=max(1,int(round(hold/np.median(np.diff(t))))); ok=np.abs(v-1)<=band
    for i in range(max(0,len(ok)-n+1)):
        if ok[i:i+n].all(): return float(t[i]-event)
    return np.nan

def evaluate_policy(cfg,model,name,scenario,seed):
    env=MMCDSTATCOMEnv(cfg,scenario,seed); obs,_=env.reset(seed=seed); rows=[]
    while True:
        a,_=model.predict(obs,deterministic=True); obs,r,term,trunc,info=env.step(a); rows.append(info)
        if term or trunc:break
    t=np.array([x["time_s"] for x in rows]); v=np.array([x["vrms_pu"] for x in rows]); th=np.array([x["thd_pct"] for x in rows]); q=np.array([x["q_error_pu"] for x in rows]); pf=np.array([x["power_factor"] for x in rows]); ef=np.array([x["action_effort"] for x in rows])
    return dict(controller=name,mean_thd_pct=float(th.mean()),p95_thd_pct=float(np.percentile(th,95)),rms_voltage_error_pct=float(100*np.sqrt(np.mean((v-1)**2))),mean_abs_q_error_pu=float(np.mean(np.abs(q))),rpca_pct_proxy=float(100*(1-np.clip(np.mean(np.abs(q))/.30,0,1))),mean_power_factor=float(pf.mean()),mean_control_effort=float(ef.mean()),settling_time_s=settling_time(t,v,scenario.sag_start_s,cfg["evaluation"]["settling_band_pu"],cfg["evaluation"]["settling_hold_s"]))

def scenarios(seed):
    return {"nominal":Scenario(seed=seed,sag_depth=0,harmonic_thd_add_pct=0,load_step_pu=0,pv_drop_fraction=0),"voltage_sag":Scenario(seed=seed,sag_depth=.2,harmonic_thd_add_pct=0,load_step_pu=0,pv_drop_fraction=0),"harmonic_burst":Scenario(seed=seed,sag_depth=0,harmonic_thd_add_pct=7,load_step_pu=0,pv_drop_fraction=0),"pv_ramp":Scenario(seed=seed,sag_depth=0,harmonic_thd_add_pct=0,load_step_pu=0,pv_drop_fraction=.35),"load_step":Scenario(seed=seed,sag_depth=0,harmonic_thd_add_pct=0,load_step_pu=.25,pv_drop_fraction=0),"multi_event":Scenario(seed=seed,sag_depth=.2,harmonic_thd_add_pct=7,load_step_pu=.25,pv_drop_fraction=.35),"noise":Scenario(seed=seed,sag_depth=.2,harmonic_thd_add_pct=7,load_step_pu=.2,pv_drop_fraction=.3,noise_scale=4),"communication_fault":Scenario(seed=seed,sag_depth=.2,harmonic_thd_add_pct=6,latency_ms=20,packet_loss=.05)}

def run_suite(cfg,quick=False):
    seed=cfg["project"]["seed"]; model,_=train_ppo(cfg,quick,"ppo_policy_temp",seed); ctrls=[PIController(dt=cfg["grid"]["control_dt_s"]),MDNSOGIStyleController(cfg["grid"]["control_dt_s"]),MPCApproxController(cfg),ForecastPIController(cfg["grid"]["control_dt_s"])]; rows=[]
    if not quick:
        sac=train_sac(cfg,quick=False,seed=seed); ctrls.append(SB3Controller(sac,"SAC"))
        dqn,levels=train_dqn(cfg,quick=False,seed=seed); ctrls.append(DQNController(dqn,levels))
        lstm,lb=train_lstm_baseline(cfg,quick=False,seed=seed); ctrls.append(LSTMAssistedController(lstm,lb,cfg["grid"]["control_dt_s"]))
    for sn,sc in scenarios(seed).items():
        for c in ctrls: m=evaluate_controller(cfg,c,sc,seed); m["scenario"]=sn; m["settling_time_s"]=np.nan; rows.append(m)
        m=evaluate_policy(cfg,model,"PPO",sc,seed); m["scenario"]=sn; rows.append(m)
    for units in cfg["evaluation"]["multi_dstatcom_units"]:
        sc=Scenario(seed=seed,units=int(units),sag_depth=.2,harmonic_thd_add_pct=6,load_step_pu=.25); m=evaluate_policy(cfg,model,"PPO",sc,seed); m.update(scenario=f"scalability_{units}_units",units=int(units)); rows.append(m)
    Path("ppo_policy_temp.zip").unlink(missing_ok=True); return pd.DataFrame(rows)

def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--config",default="config.yaml"); ap.add_argument("--quick",action="store_true"); ap.add_argument("--output",default="experiment_results.csv"); a=ap.parse_args(); df=run_suite(load_config(a.config),a.quick); df.to_csv(a.output,index=False); print(df.to_string(index=False))
if __name__=="__main__":main()
