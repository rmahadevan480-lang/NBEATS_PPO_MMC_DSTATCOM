from __future__ import annotations
import argparse,json,socket,time
from dataclasses import dataclass,field
import numpy as np
@dataclass
class Stats:
    rtt:list=field(default_factory=list); sent:int=0; received:int=0; timeouts:int=0
    def summary(self):
        a=np.asarray(self.rtt,float); q=lambda p:float(np.percentile(a,p)) if len(a) else None; return dict(sent=self.sent,received=self.received,timeouts=self.timeouts,loss_fraction=float(1-self.received/self.sent) if self.sent else 0,mean_rtt_ms=float(a.mean()) if len(a) else None,p50_rtt_ms=q(50),p95_rtt_ms=q(95),p99_rtt_ms=q(99))
class CosimClient:
    def __init__(self,host,port,timeout=2.): self.host=host; self.port=port; self.timeout=timeout; self.stats=Stats()
    def __enter__(self): self.sock=socket.create_connection((self.host,self.port),timeout=self.timeout); self.sock.settimeout(self.timeout); self.f=self.sock.makefile("rwb",buffering=0); return self
    def __exit__(self,*_): self.f.close(); self.sock.close()
    def exchange(self,obj):
        t=time.perf_counter_ns(); self.stats.sent+=1
        try:
            self.f.write((json.dumps(obj,separators=(",",":"))+"\n").encode()); line=self.f.readline()
            if not line: raise TimeoutError
            self.stats.received+=1; self.stats.rtt.append((time.perf_counter_ns()-t)/1e6); return json.loads(line)
        except (socket.timeout,TimeoutError): self.stats.timeouts+=1; return None
def heuristic(s):
    u=2.5*(1-float(s.get("vrms_pu",1)))+.10*max(float(s.get("thd_pct",2.5))-2.5,0)+.25*float(s.get("q_error_pu",0)); u=float(np.clip(u,-1,1)); return [u,u,u]
def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--host",default="127.0.0.1"); ap.add_argument("--port",type=int,default=50007); ap.add_argument("--steps",type=int,default=100); ap.add_argument("--dt",type=float,default=.01); a=ap.parse_args(); state=dict(vrms_pu=1.,thd_pct=2.5,q_error_pu=0.,vdc_pu=1.,pv_power_pu=.8)
    with CosimClient(a.host,a.port) as c:
        for k in range(a.steps):
            r=c.exchange(dict(seq=k,time=k*a.dt,**state,action=heuristic(state),tx_time_ns=time.time_ns()))
            if r: state.update(r.get("state",{}))
        print(json.dumps(c.stats.summary(),indent=2))
if __name__=="__main__":main()
