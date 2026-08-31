from __future__ import annotations
import argparse,json,copy
from dataclasses import dataclass
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader,TensorDataset
from data_pipeline import load_config,generate_demo_data,load_paper_csv,chronological_split,build_forecast_windows,fit_standardizer

FEATURES=["pv_power_kw","irradiance_wm2","temperature_c","vrms_pu","thd_pct","q_error_pu","load_pu"]
TARGETS=["pv_power_kw","vrms_pu","thd_pct","q_error_pu"]

class Block(nn.Module):
    def __init__(self,din,dback,dfor,hid,layers,drop):
        super().__init__(); seq=[]; d=din
        for _ in range(layers): seq += [nn.Linear(d,hid),nn.ReLU(),nn.Dropout(drop)]; d=hid
        self.mlp=nn.Sequential(*seq); self.back=nn.Linear(hid,dback); self.fore=nn.Linear(hid,dfor)
    def forward(self,x): h=self.mlp(x); return self.back(h),self.fore(h)

class NBeatsForecaster(nn.Module):
    def __init__(self,lookback,n_features,horizon,n_targets,hidden_dim=128,blocks=6,layers_per_block=4,dropout=.05):
        super().__init__(); self.lookback=lookback; self.n_features=n_features; self.horizon=horizon; self.n_targets=n_targets; din=lookback*n_features; dout=horizon*n_targets; self.stack=nn.ModuleList([Block(din,din,dout,hidden_dim,layers_per_block,dropout) for _ in range(blocks)])
    def forward(self,x):
        residual=x.reshape(x.shape[0],-1); forecast=torch.zeros((x.shape[0],self.horizon*self.n_targets),device=x.device,dtype=x.dtype)
        for b in self.stack: back,fore=b(residual); residual=residual-back; forecast=forecast+fore
        return forecast.view(x.shape[0],self.horizon,self.n_targets)

@dataclass
class Bundle:
    model:NBeatsForecaster; x_mean:np.ndarray; x_scale:np.ndarray; y_mean:np.ndarray; y_scale:np.ndarray
    def predict(self,x):
        z=np.asarray(x,np.float32); z=z[None] if z.ndim==2 else z; z=(z-self.x_mean)/self.x_scale; self.model.eval();
        with torch.no_grad(): p=self.model(torch.from_numpy(z)).numpy()
        return p*self.y_scale+self.y_mean

def train_nbeats(df,cfg,quick=False,horizon_override=None):
    torch.manual_seed(cfg["project"]["seed"]); np.random.seed(cfg["project"]["seed"]); lb=cfg["data"]["lookback_steps"]; h=int(horizon_override or cfg["data"]["forecast_horizon_steps"]); tr,va,te=chronological_split(df,cfg)
    xt,yt=build_forecast_windows(tr,lb,h,FEATURES,TARGETS); xv,yv=build_forecast_windows(va,lb,h,FEATURES,TARGETS); xe,ye=build_forecast_windows(te,lb,h,FEATURES,TARGETS); xs=fit_standardizer(xt.reshape(-1,xt.shape[-1])); ys=fit_standardizer(yt.reshape(-1,yt.shape[-1])); sc=lambda x,y:(((x-xs.mean)/xs.scale).astype(np.float32),((y-ys.mean)/ys.scale).astype(np.float32)); xt,yt=sc(xt,yt); xv,yv=sc(xv,yv); xe_s,ye_s=sc(xe,ye)
    c=cfg["nbeats"]; m=NBeatsForecaster(lb,len(FEATURES),h,len(TARGETS),c["hidden_dim"],c["blocks"],c["layers_per_block"],c["dropout"]); opt=torch.optim.Adam(m.parameters(),lr=c["learning_rate"],weight_decay=c["weight_decay"]); lossfn=nn.MSELoss(); dl=DataLoader(TensorDataset(torch.from_numpy(xt),torch.from_numpy(yt)),batch_size=c["batch_size"],shuffle=True); epochs=c["quick_epochs"] if quick else c["epochs"]; best=1e99; state=copy.deepcopy(m.state_dict()); patience=0
    for ep in range(epochs):
        m.train()
        for x,y in dl: opt.zero_grad(); loss=lossfn(m(x),y); loss.backward(); nn.utils.clip_grad_norm_(m.parameters(),5); opt.step()
        m.eval();
        with torch.no_grad(): vl=float(lossfn(m(torch.from_numpy(xv)),torch.from_numpy(yv)))
        if vl<best-1e-7: best=vl; state=copy.deepcopy(m.state_dict()); patience=0
        else: patience+=1
        if patience>=c["early_stopping_patience"]: break
    m.load_state_dict(state); m.eval();
    with torch.no_grad(): pred=m(torch.from_numpy(xe_s)).numpy()*ys.scale+ys.mean
    err=pred-ye; rmse=np.sqrt(np.mean(err**2,axis=(0,1))); mae=np.mean(np.abs(err),axis=(0,1)); metrics={f"{TARGETS[i]}_rmse":float(rmse[i]) for i in range(4)}|{f"{TARGETS[i]}_mae":float(mae[i]) for i in range(4)}|{"best_val_mse_scaled":best,"parameter_count":sum(p.numel() for p in m.parameters())}
    return Bundle(m,xs.mean,xs.scale,ys.mean,ys.scale),metrics

def save_bundle(b,path,metrics=None): torch.save({"state_dict":b.model.state_dict(),"arch":dict(lookback=b.model.lookback,n_features=b.model.n_features,horizon=b.model.horizon,n_targets=b.model.n_targets),"x_mean":b.x_mean,"x_scale":b.x_scale,"y_mean":b.y_mean,"y_scale":b.y_scale,"metrics":metrics or {}},path)

def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--config",default="config.yaml"); ap.add_argument("--mode",choices=["demo","paper"],default="demo"); ap.add_argument("--data"); ap.add_argument("--quick",action="store_true"); ap.add_argument("--output",default="nbeats_model.pt"); a=ap.parse_args(); cfg=load_config(a.config); df=load_paper_csv(a.data,cfg) if a.mode=="paper" else generate_demo_data(cfg,6000 if a.quick else cfg["data"]["target_samples"]); b,m=train_nbeats(df,cfg,a.quick); save_bundle(b,a.output,m); Path(a.output+".metrics.json").write_text(json.dumps(m,indent=2)); print(json.dumps(m,indent=2))
if __name__=="__main__": main()
