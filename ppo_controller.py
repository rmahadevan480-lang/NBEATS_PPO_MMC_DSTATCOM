from __future__ import annotations
import argparse,json
from pathlib import Path
import numpy as np
from stable_baselines3 import PPO
from mmc_dstatcom_env import MMCDSTATCOMEnv
from data_pipeline import load_config

def train_ppo(cfg,quick=False,output_path="ppo_policy",seed=None):
    seed=int(cfg["project"]["seed"] if seed is None else seed); p=cfg["ppo"]; env=MMCDSTATCOMEnv(cfg,seed=seed); model=PPO("MlpPolicy",env,learning_rate=p["learning_rate"],n_steps=p["n_steps"],batch_size=p["batch_size"],n_epochs=p["epochs_per_update"],gamma=p["gamma_rl"],gae_lambda=p["gae_lambda"],clip_range=p["clip_ratio"],ent_coef=p["entropy_coefficient"],vf_coef=p["value_function_coefficient"],max_grad_norm=p["max_grad_norm"],policy_kwargs={"net_arch":dict(pi=[128,128],vf=[128,128])},seed=seed,verbose=0)
    total=p["quick_total_timesteps"] if quick else p["full_total_timesteps"]; model.learn(total_timesteps=total,progress_bar=False); model.save(output_path); m=evaluate_ppo(model,cfg,seed+7); m.update(total_timesteps=int(total),seed=seed); return model,m

def evaluate_ppo(model,cfg,seed=101):
    env=MMCDSTATCOMEnv(cfg,seed=seed); obs,_=env.reset(seed=seed); rows=[]
    while True:
        action,_=model.predict(obs,deterministic=True); obs,r,term,trunc,info=env.step(action); rows.append(info|{"reward":r})
        if term or trunc: break
    v=np.array([x["vrms_pu"] for x in rows]); thd=np.array([x["thd_pct"] for x in rows]); q=np.array([x["q_error_pu"] for x in rows]); pf=np.array([x["power_factor"] for x in rows]); effort=np.array([x["action_effort"] for x in rows])
    return dict(mean_thd_pct=float(thd.mean()),p95_thd_pct=float(np.percentile(thd,95)),rms_voltage_error_pct=float(100*np.sqrt(np.mean((v-1)**2))),mean_abs_q_error_pu=float(np.mean(np.abs(q))),rpca_pct_proxy=float(100*(1-np.clip(np.mean(np.abs(q))/.30,0,1))),mean_power_factor=float(pf.mean()),mean_control_effort=float(effort.mean()),mean_reward=float(np.mean([x["reward"] for x in rows])))

def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--config",default="config.yaml"); ap.add_argument("--quick",action="store_true"); ap.add_argument("--output",default="ppo_policy"); a=ap.parse_args(); cfg=load_config(a.config); _,m=train_ppo(cfg,a.quick,a.output); Path(a.output+".metrics.json").write_text(json.dumps(m,indent=2)); print(json.dumps(m,indent=2))
if __name__=="__main__": main()
