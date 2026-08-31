from __future__ import annotations
from dataclasses import dataclass
from typing import Optional
import gymnasium as gym
import numpy as np
from gymnasium import spaces

@dataclass
class Scenario:
    seed:int=0; sag_start_s:float=1.; sag_depth:float=.20; sag_duration_s:float=.60
    harmonic_start_s:float=2.5; harmonic_duration_s:float=.80; harmonic_thd_add_pct:float=6.
    load_step_start_s:float=4.; load_step_pu:float=.20; pv_drop_start_s:float=3.1; pv_drop_fraction:float=.30
    latency_ms:float=0.; packet_loss:float=0.; noise_scale:float=1.; units:int=1

class MMCDSTATCOMEnv(gym.Env):
    metadata={"render_modes":[]}
    def __init__(self,cfg,scenario:Optional[Scenario]=None,seed:Optional[int]=None):
        super().__init__(); self.cfg=cfg; self.scenario=scenario or Scenario(seed=int(seed or cfg["project"]["seed"])); self.dt=float(cfg["grid"]["control_dt_s"]); self.max_steps=int(round(cfg["evaluation"]["episode_seconds"]/self.dt)); self.rng=np.random.default_rng(self.scenario.seed)
        self.observation_space=spaces.Box(np.array([.5,-.5,0,-1,0,.5,0,0,0,0,0,0,.5,0,-1],np.float32),np.array([1.5,.5,2,1,1,1.5,.5,1.2,2,2,2,1.2,1.5,2,1],np.float32),dtype=np.float32)
        self.action_space=spaces.Box(-np.ones(3,np.float32),np.ones(3,np.float32),dtype=np.float32)
        self.delay_steps=max(0,int(round(self.scenario.latency_ms/1000/self.dt))); self.external_forecast=None; self.reset(seed=self.scenario.seed)
    def _event(self,t,s,d): return 1. if s<=t<s+d else 0.
    def _dist(self,t):
        s=self.scenario; sag=s.sag_depth*self._event(t,s.sag_start_s,s.sag_duration_s); harm=s.harmonic_thd_add_pct*self._event(t,s.harmonic_start_s,s.harmonic_duration_s); load=.72+.08*np.sin(2*np.pi*t/1.4)+s.load_step_pu*(t>=s.load_step_start_s); pv=(.78+.12*np.sin(2*np.pi*t/5))*(1-s.pv_drop_fraction*(t>=s.pv_drop_start_s)); return dict(sag=sag,harm=harm,load=float(np.clip(load,.3,1.3)),pv=float(np.clip(pv,.05,1.05)))
    def _forecast(self,t):
        d=self._dist(min(t+1,self.max_steps*self.dt)); return np.array([d["pv"],np.clip(1-d["sag"]+.02*(d["pv"]-d["load"]),.5,1.5),np.clip(2.2+d["harm"]+2.5*max(d["load"]-.75,0),0,20)/10,np.clip(.22*(d["load"]-.7),-1,1)],np.float32)
    def set_external_forecast(self,x): self.external_forecast=None if x is None else np.asarray(x,np.float32).reshape(4)
    def _obs(self):
        f=self.external_forecast if self.external_forecast is not None else self._forecast(self.time); th=self.thd/10
        x=np.array([self.v,self.v-1,th,self.q,self.pf,self.vdc,self.cap,self.pv,.25*th,.48*th,.27*th,*f],np.float32); return np.clip(x,self.observation_space.low,self.observation_space.high)
    def reset(self,*,seed=None,options=None):
        super().reset(seed=seed); self.rng=np.random.default_rng(self.scenario.seed if seed is None else seed); self.k=0; self.time=0.; self.v=1.; self.thd=2.5; self.q=.05; self.vdc=1.; self.cap=.01; self.pf=.985; self.pv=.78; self.prev=np.zeros(3,np.float32); self.queue=[np.zeros(3,np.float32) for _ in range(self.delay_steps+1)]; self.external_forecast=None; return self._obs(),{}
    def step(self,action):
        a=np.clip(np.asarray(action,np.float32).reshape(3),-1,1); slew=float(self.cfg["mmc"]["action_slew_limit_per_step"]); a=np.clip(a,self.prev-slew,self.prev+slew); sent=self.prev.copy() if self.rng.random()<self.scenario.packet_loss else a.copy(); dropped=int(not np.array_equal(sent,a)); self.queue.append(sent); applied=self.queue.pop(0)
        self.time=self.k*self.dt; d=self._dist(self.time); self.pv=d["pv"]; support=float(applied.mean())*min(1,self.scenario.units/2); unb=float(applied.std()); target_v=1-d["sag"]+.025*(d["pv"]-d["load"]); target_q=.22*(d["load"]-.7); base_thd=2.1+3*max(d["load"]-.7,0)+d["harm"]
        self.v+=self.dt/.06*((target_v+.12*support)-self.v); self.q+=self.dt/.05*((target_q-.60*support)-self.q); self.thd+=self.dt/.07*(max(.4,base_thd-5*abs(support)-1.2*max(0,.4-unb))-self.thd); self.vdc+=self.dt/.12*((1+.018*(d["pv"]-d["load"])-.015*abs(support))-self.vdc); self.cap+=self.dt/.10*((.008+.025*unb+.005*abs(self.q))-self.cap); self.pf=float(np.clip(1-.24*abs(self.q),.70,.9999))
        self.v+=self.rng.normal(0,self.cfg["disturbances"]["measurement_noise_std_pu"]*self.scenario.noise_scale); self.thd=max(0,self.thd+self.rng.normal(0,self.cfg["disturbances"]["thd_noise_std_pct"]*self.scenario.noise_scale))
        r=self.cfg["reward"]; thdp=(max(self.thd-r["thd_target_pct"],0)/10)**2; vp=max(abs(self.v-1)-r["voltage_deadband_pu"],0)**2; change=float(np.mean(np.abs(a-self.prev))); reward=-r["w_thd"]*thdp-r["w_voltage"]*20*vp-r["w_reactive"]*self.q**2-r["w_balance"]*self.cap**2-r["w_switching"]*change+r["w_pf"]*max(self.pf-.95,0)
        info=dict(time_s=self.time,vrms_pu=float(self.v),thd_pct=float(self.thd),q_error_pu=float(self.q),vdc_pu=float(self.vdc),cap_imbalance_pu=float(self.cap),power_factor=self.pf,pv_power_pu=self.pv,action_effort=float(np.mean(np.abs(a))),action_delta=change,packet_dropped=dropped,units=self.scenario.units)
        self.prev=a.copy(); self.k+=1; return self._obs(),float(reward),False,self.k>=self.max_steps,info
