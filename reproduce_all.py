from __future__ import annotations
import argparse,json,platform,sys,time
from pathlib import Path
import numpy as np,pandas as pd,torch
from data_pipeline import load_config,generate_demo_data,load_paper_csv,save_run_metadata
from nbeats_forecaster import train_nbeats,save_bundle
from ppo_controller import train_ppo
from experiment_suite import run_suite
from statistical_validation import run_validation
from deployment_analysis import analyze

def versions():
    import gymnasium,stable_baselines3,yaml
    return dict(python=sys.version,platform=platform.platform(),numpy=np.__version__,pandas=pd.__version__,torch=torch.__version__,gymnasium=gymnasium.__version__,stable_baselines3=stable_baselines3.__version__,pyyaml=yaml.__version__,cuda_available=torch.cuda.is_available(),cuda_device=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None)
def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--config",default="config.yaml"); ap.add_argument("--mode",choices=["demo","paper"],default="demo"); ap.add_argument("--data"); ap.add_argument("--quick",action="store_true"); ap.add_argument("--output-dir",default="repro_results"); a=ap.parse_args(); cfg=load_config(a.config); out=Path(a.output_dir); out.mkdir(parents=True,exist_ok=True); t=time.time()
    if a.mode=="paper":
        if not a.data: raise SystemExit("--data required in paper mode")
        df=load_paper_csv(a.data,cfg); data=a.data
    else: df=generate_demo_data(cfg,6000 if a.quick else cfg["data"]["target_samples"]); df.to_csv(out/"synthetic_demo_data.csv",index=False); data=None
    print("1/5 N-BEATS"); b,fm=train_nbeats(df,cfg,a.quick); save_bundle(b,out/"nbeats_model.pt",fm); (out/"forecast_metrics.json").write_text(json.dumps(fm,indent=2))
    print("2/5 PPO"); _,pm=train_ppo(cfg,a.quick,str(out/"ppo_policy"),cfg["project"]["seed"]); (out/"ppo_metrics.json").write_text(json.dumps(pm,indent=2))
    print("3/5 comparative experiments"); ex=run_suite(cfg,a.quick); ex.to_csv(out/"experiment_results.csv",index=False)
    print("4/5 repeated-seed statistics"); raw,st=run_validation(cfg,a.quick); raw.to_csv(out/"repeated_trials.csv",index=False); st.to_csv(out/"statistical_summary.csv",index=False)
    print("5/5 deployment analysis"); dep=analyze(cfg,a.quick,str(out/"ppo_policy.zip")); (out/"deployment_analysis.json").write_text(json.dumps(dep,indent=2))
    save_run_metadata(out/"run_metadata.json",cfg,a.mode,data,{"elapsed_seconds":time.time()-t,"versions":versions(),"quick":a.quick}); print("Completed:",out.resolve())
if __name__=="__main__":main()
