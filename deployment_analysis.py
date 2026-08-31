from __future__ import annotations
import argparse,json,time
from pathlib import Path
import numpy as np
from stable_baselines3 import PPO
from data_pipeline import load_config,generate_demo_data
from nbeats_forecaster import train_nbeats
from mmc_dstatcom_env import MMCDSTATCOMEnv

def latency(fn,warmup=10,repeats=100):
    for _ in range(warmup): fn()
    a=[]
    for _ in range(repeats):
        t=time.perf_counter_ns(); fn(); a.append((time.perf_counter_ns()-t)/1e6)
    a=np.asarray(a); return dict(mean_ms=float(a.mean()),p50_ms=float(np.percentile(a,50)),p95_ms=float(np.percentile(a,95)),p99_ms=float(np.percentile(a,99)))
def switching_proxy(cfg,actions,phase_current_a=20.):
    d=cfg["device_proxy"]; dt=cfg["grid"]["control_dt_s"]; eq=3*2*cfg["mmc"]["submodules_per_arm"]; delta=np.abs(np.diff(actions,axis=0)); effort=float(delta.mean()); ev=float(np.sum(delta>.02)/(actions.shape[0]*dt)*eq); pcond=phase_current_a**2*d["on_resistance_ohm"]*.5*eq; psw=ev*d["switching_energy_j_per_event"]; total=pcond+psw; rise=total*d["thermal_resistance_k_per_w"]; return dict(switching_effort_index=effort,estimated_switching_events_per_s=ev,conduction_loss_proxy_w=float(pcond),switching_loss_proxy_w=float(psw),total_loss_proxy_w=float(total),junction_temperature_rise_proxy_c=float(rise),estimated_junction_temperature_proxy_c=float(d["ambient_temperature_c"]+rise))
def analyze(cfg,quick=False,ppo_path=None):
    df=generate_demo_data(cfg,4000 if quick else 12000); bundle,m=train_nbeats(df,cfg,quick); x=df[["pv_power_kw","irradiance_wm2","temperature_c","vrms_pu","thd_pct","q_error_pu","load_pu"]].to_numpy(np.float32)[-bundle.model.lookback:]; out=dict(nbeats_parameter_count=sum(p.numel() for p in bundle.model.parameters()),nbeats_estimated_fp32_size_mb=sum(p.numel() for p in bundle.model.parameters())*4/1024**2,nbeats_inference_latency=latency(lambda:bundle.predict(x),repeats=30 if quick else 150),nbeats_metrics=m)
    if ppo_path and Path(ppo_path).exists():
        model=PPO.load(ppo_path); env=MMCDSTATCOMEnv(cfg,seed=cfg["project"]["seed"]); obs,_=env.reset(); out["ppo_inference_latency"]=latency(lambda:model.predict(obs,deterministic=True),repeats=50 if quick else 250); actions=[]
        while True:
            a,_=model.predict(obs,deterministic=True); actions.append(np.asarray(a).reshape(-1)); obs,_,term,trunc,_=env.step(a)
            if term or trunc:break
        out["switching_and_thermal_proxy"]=switching_proxy(cfg,np.asarray(actions))
    else: out["ppo_inference_latency"]=None; out["switching_and_thermal_proxy"]="Provide --ppo-policy to evaluate a saved policy."
    return out
def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--config",default="config.yaml"); ap.add_argument("--quick",action="store_true"); ap.add_argument("--ppo-policy"); ap.add_argument("--output",default="deployment_analysis.json"); a=ap.parse_args(); r=analyze(load_config(a.config),a.quick,a.ppo_policy); Path(a.output).write_text(json.dumps(r,indent=2)); print(json.dumps(r,indent=2))
if __name__=="__main__":main()
