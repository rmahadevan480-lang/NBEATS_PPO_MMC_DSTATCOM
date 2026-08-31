from __future__ import annotations
import numpy as np
from mmc_dstatcom_env import MMCDSTATCOMEnv,Scenario

class PIController:
    name="PI"
    def __init__(self,kp=2.4,ki=16.,dt=.01): self.kp=kp; self.ki=ki; self.dt=dt; self.integral=0.
    def reset(self): self.integral=0.
    def act(self,obs):
        e=1-float(obs[0]); self.integral=float(np.clip(self.integral+e*self.dt,-.4,.4)); u=self.kp*e+self.ki*self.integral+.25*float(obs[3]); return np.full(3,np.clip(u,-1,1),np.float32)

class MDNSOGIStyleController:
    name="MDNSOGI-style"
    def __init__(self,dt=.01): self.pi=PIController(2.,11.,dt)
    def reset(self): self.pi.reset()
    def act(self,obs):
        base=self.pi.act(obs); ff=.15*(float(obs[8])+1.2*float(obs[9])+float(obs[10]))+.20*float(obs[3]); return np.clip(base+ff,-1,1).astype(np.float32)

class MPCApproxController:
    name="MPC-approx"
    def __init__(self,cfg): self.levels=np.linspace(-1,1,17)
    def reset(self): pass
    def act(self,obs):
        v=float(obs[0]); th=float(obs[2]); q=float(obs[3]); fv=float(obs[12]); fth=float(obs[13]); fq=float(obs[14]); best=(1e9,0.)
        for u in self.levels:
            vn=.7*v+.3*(fv+.11*u); tn=max(.04,.72*th+.28*(fth-.45*abs(u))); qn=.65*q+.35*(fq-.55*u); cost=30*(vn-1)**2+1.5*tn**2+qn**2+.02*u*u
            if cost<best[0]: best=(cost,u)
        return np.full(3,best[1],np.float32)

class ForecastPIController:
    name="Forecast-assisted PI"
    def __init__(self,dt=.01): self.pi=PIController(2.2,12.,dt)
    def reset(self): self.pi.reset()
    def act(self,obs):
        b=self.pi.act(obs); ff=.8*(1-float(obs[12]))+.18*float(obs[13])+.20*float(obs[14]); return np.clip(b+ff,-1,1).astype(np.float32)

def evaluate_controller(cfg,controller,scenario=None,seed=42):
    env=MMCDSTATCOMEnv(cfg,scenario or Scenario(seed=seed),seed); obs,_=env.reset(seed=seed); controller.reset(); rows=[]
    while True:
        obs,r,term,trunc,info=env.step(controller.act(obs)); rows.append(info)
        if term or trunc: break
    v=np.array([x["vrms_pu"] for x in rows]); th=np.array([x["thd_pct"] for x in rows]); q=np.array([x["q_error_pu"] for x in rows]); pf=np.array([x["power_factor"] for x in rows]); effort=np.array([x["action_effort"] for x in rows]); return dict(controller=controller.name,mean_thd_pct=float(th.mean()),p95_thd_pct=float(np.percentile(th,95)),rms_voltage_error_pct=float(100*np.sqrt(np.mean((v-1)**2))),mean_abs_q_error_pu=float(np.mean(np.abs(q))),rpca_pct_proxy=float(100*(1-np.clip(np.mean(np.abs(q))/.30,0,1))),mean_power_factor=float(pf.mean()),mean_control_effort=float(effort.mean()))

# Optional recent AI baselines. They are trained only in the full experiment suite
# because reviewer smoke tests should remain computationally light.

def train_sac(cfg, quick=True, seed=42):
    from stable_baselines3 import SAC
    env=MMCDSTATCOMEnv(cfg,seed=seed); steps=8000 if quick else 150000
    model=SAC("MlpPolicy",env,learning_rate=3e-4,buffer_size=50000 if quick else 250000,batch_size=128,gamma=.99,train_freq=1,gradient_steps=1,seed=seed,verbose=0,policy_kwargs={"net_arch":[128,128]})
    model.learn(total_timesteps=steps,progress_bar=False); return model

class SB3Controller:
    def __init__(self,model,name): self.model=model; self.name=name
    def reset(self): pass
    def act(self,obs):
        a,_=self.model.predict(obs,deterministic=True); return np.asarray(a,np.float32)

def train_dqn(cfg,quick=True,seed=42):
    import gymnasium as gym
    from gymnasium import spaces
    from stable_baselines3 import DQN
    class Adapter(gym.Env):
        def __init__(self):
            super().__init__(); self.base=MMCDSTATCOMEnv(cfg,seed=seed); self.observation_space=self.base.observation_space; self.action_space=spaces.Discrete(9); self.levels=np.linspace(-1,1,9,dtype=np.float32)
        def reset(self,*,seed=None,options=None): return self.base.reset(seed=seed,options=options)
        def step(self,a): return self.base.step(np.full(3,self.levels[int(a)],np.float32))
    env=Adapter(); steps=8000 if quick else 150000
    model=DQN("MlpPolicy",env,learning_rate=5e-4,buffer_size=50000 if quick else 250000,batch_size=128,gamma=.99,seed=seed,verbose=0,policy_kwargs={"net_arch":[128,128]}); model.learn(total_timesteps=steps,progress_bar=False); return model,env.levels

class DQNController:
    name="DQN"
    def __init__(self,model,levels): self.model=model; self.levels=levels
    def reset(self): pass
    def act(self,obs):
        i,_=self.model.predict(obs,deterministic=True); u=float(self.levels[int(i)]); return np.full(3,u,np.float32)

def train_lstm_baseline(cfg,quick=True,seed=42):
    """Train a compact LSTM one-step predictor on control-environment rollouts."""
    import torch
    import torch.nn as nn
    rng=np.random.default_rng(seed); env=MMCDSTATCOMEnv(cfg,seed=seed); obs,_=env.reset(seed=seed); seq=[]
    steps=2500 if quick else 12000
    for k in range(steps):
        a=np.full(3,rng.uniform(-.5,.5),np.float32); nxt,_,term,trunc,_=env.step(a); seq.append((obs.copy(),nxt[[0,2,3]].copy())); obs=nxt
        if term or trunc: obs,_=env.reset(seed=seed+k+1)
    X=np.stack([x for x,_ in seq]).astype(np.float32); Y=np.stack([y for _,y in seq]).astype(np.float32); lookback=8; xs=[]; ys=[]
    for i in range(len(X)-lookback): xs.append(X[i:i+lookback]); ys.append(Y[i+lookback])
    xt=torch.from_numpy(np.asarray(xs)); yt=torch.from_numpy(np.asarray(ys))
    class Net(nn.Module):
        def __init__(self,d): super().__init__(); self.lstm=nn.LSTM(d,64,batch_first=True); self.head=nn.Linear(64,3)
        def forward(self,x): y,_=self.lstm(x); return self.head(y[:,-1])
    torch.manual_seed(seed); net=Net(X.shape[1]); opt=torch.optim.Adam(net.parameters(),lr=1e-3); loss=nn.MSELoss(); epochs=2 if quick else 8; bs=128
    for _ in range(epochs):
        order=torch.randperm(len(xt))
        for j in range(0,len(xt),bs):
            idx=order[j:j+bs]; opt.zero_grad(); l=loss(net(xt[idx]),yt[idx]); l.backward(); opt.step()
    return net.eval(),lookback

class LSTMAssistedController:
    name="LSTM-assisted"
    def __init__(self,net,lookback,dt=.01): self.net=net; self.lookback=lookback; self.pi=PIController(2.0,10.0,dt); self.hist=[]
    def reset(self): self.pi.reset(); self.hist=[]
    def act(self,obs):
        import torch
        self.hist.append(np.asarray(obs,np.float32).copy()); self.hist=self.hist[-self.lookback:]
        base=self.pi.act(obs)
        if len(self.hist)<self.lookback: return base
        with torch.no_grad(): pred=self.net(torch.from_numpy(np.stack(self.hist)[None])).numpy()[0]
        v_next,thd_scaled,q_next=map(float,pred); ff=.8*(1-v_next)+.12*max(thd_scaled-.25,0)+.18*q_next; return np.clip(base+ff,-1,1).astype(np.float32)
