from __future__ import annotations
import math
import numpy as np
from data_pipeline import load_config,generate_demo_data,chronological_split,build_forecast_windows
from mmc_dstatcom_env import MMCDSTATCOMEnv,Scenario
from baseline_controllers import PIController,evaluate_controller
from nbeats_forecaster import NBeatsForecaster

def test_config():
    c=load_config(); assert c["grid"]["line_line_voltage_v"]==415.; assert c["pv"]["rated_power_kw"]==20.; assert c["mmc"]["submodules_per_arm"]==5; assert c["ppo"]["clip_ratio"]==.2
def test_demo_deterministic():
    c=load_config(); a=generate_demo_data(c,1000,7); b=generate_demo_data(c,1000,7); cols=["pv_power_kw","vrms_pu","thd_pct","q_error_pu"]; assert np.allclose(a[cols],b[cols]); assert (a.data_source=="synthetic_demo").all()
def test_split():
    c=load_config(); d=generate_demo_data(c,1200,3); tr,va,te=chronological_split(d,c); assert tr.timestamp.max()<va.timestamp.min()<te.timestamp.min()
def test_windows():
    c=load_config(); d=generate_demo_data(c,500,3); x,y=build_forecast_windows(d,60,20,["pv_power_kw","vrms_pu","thd_pct"],["pv_power_kw","vrms_pu"]); assert x.shape[1:]==(60,3); assert y.shape[1:]==(20,2)
def test_model():
    import torch; m=NBeatsForecaster(60,7,20,4,32,2,2,0); y=m(torch.zeros(5,60,7)); assert tuple(y.shape)==(5,20,4)
def test_env():
    c=load_config(); e=MMCDSTATCOMEnv(c,Scenario(seed=1),1); o,_=e.reset(seed=1); assert e.observation_space.contains(o)
    for _ in range(20): o,r,t,tr,i=e.step(e.action_space.sample()); assert e.observation_space.contains(o); assert math.isfinite(r)
def test_pi():
    c=load_config(); m=evaluate_controller(c,PIController(dt=c["grid"]["control_dt_s"]),Scenario(seed=4,sag_depth=.2,harmonic_thd_add_pct=5),4); assert 0<=m["mean_thd_pct"]<30; assert 0<=m["mean_power_factor"]<=1
def main():
    tests=[test_config,test_demo_deterministic,test_split,test_windows,test_model,test_env,test_pi]; fails=[]
    for t in tests:
        try:t(); print("[PASS]",t.__name__)
        except Exception as e: print("[FAIL]",t.__name__,e); fails.append(t.__name__)
    if fails: raise SystemExit(f"{len(fails)} test(s) failed")
    print(f"All {len(tests)} reproducibility tests passed.")
if __name__=="__main__":main()
