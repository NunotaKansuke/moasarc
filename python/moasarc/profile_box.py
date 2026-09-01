"""Continuation profile likelihoods and invariant-coordinate search boxes."""
from __future__ import annotations
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import numpy as np

Y_NAMES=("t0","tE","u0","rho","q","s","alpha","piEN","piEE")

@dataclass(frozen=True)
class ProfileBoxConfig:
    thresholds: tuple=(1.,4.,9.,16.,25.)
    initial_step: float=.08
    step_growth: float=1.65
    max_steps: int=24
    refinement_steps: int=6
    envelope_samples: int=4096
    anomaly_coordinate: str="sqrt_q" # or q
    seed: int=0

@dataclass
class ProfilePoint:
    coordinate: str; direction: int; value: float; chi2: float; delta_chi2: float
    solution: list; success: bool; message: str

class InvariantCoordinates:
    """The requested weakly-correlated light-curve coordinate system."""
    names=("t0","log_tE","log_tErho","log_tEu0","log_tE_sqrtq","log_s","alpha","piEN","piEE")
    def __init__(self, anomaly_coordinate="sqrt_q"):
        if anomaly_coordinate not in {"sqrt_q","q"}: raise ValueError("anomaly_coordinate must be sqrt_q or q")
        self.anomaly_coordinate=anomaly_coordinate
        suffix="sqrtq" if anomaly_coordinate=="sqrt_q" else "q"
        self.names=self.names[:4]+(f"log_tE_{suffix}",)+self.names[5:]
    def forward(self,y):
        y=np.asarray(y,float); tE=y[...,1]
        qterm=np.sqrt(y[...,4]) if self.anomaly_coordinate=="sqrt_q" else y[...,4]
        return np.stack((y[...,0],np.log(tE),np.log(tE*y[...,3]),np.log(tE*y[...,2]),np.log(tE*qterm),np.log(y[...,5]),y[...,6],y[...,7],y[...,8]),axis=-1)
    def inverse(self,x):
        x=np.asarray(x,float); tE=np.exp(x[...,1]); qratio=np.exp(x[...,4])/tE
        q=qratio*qratio if self.anomaly_coordinate=="sqrt_q" else qratio
        return np.stack((x[...,0],tE,np.exp(x[...,3])/tE,np.exp(x[...,2])/tE,q,np.exp(x[...,5]),((x[...,6]+np.pi)%(2*np.pi))-np.pi,x[...,7],x[...,8]),axis=-1)

def build_profile_box(chi2, y0, reoptimize, *, config=None):
    """Profile each invariant coordinate using a continuation optimizer.

    ``reoptimize(index, fixed_value, initial_x)`` must return
    ``(optimized_x, chi2, success, message)``.  It is deliberately injected so
    callers can use the existing vectorized moasarc optimizer/worker pool.
    """
    cfg=ProfileBoxConfig() if config is None else config; y0=np.asarray(y0,float); tr=InvariantCoordinates(cfg.anomaly_coordinate); x0=tr.forward(y0); base=float(chi2(y0)); points=[]; bounds={}
    for j,name in enumerate(tr.names):
        sides=[]
        for sign in (-1,1):
            last=x0.copy(); last_chi=base
            # Best-fit-only numerical seed: t0 starts at its floating-point
            # local resolution while dimensionless/log coordinates grow from
            # their own scale.  This is expanded by continuation, never user
            # supplied walker scatter.
            step=max(np.sqrt(np.finfo(float).eps)*max(abs(x0[j]),1.0), 1.0e-6)
            side=[]
            for _ in range(cfg.max_steps):
                fixed=x0[j]+sign*step; sol,value,ok,msg=reoptimize(j,float(fixed),last)
                sol=np.asarray(sol,float); point=ProfilePoint(name,sign,float(fixed),float(value),float(value-base),sol.tolist(),bool(ok),str(msg)); points.append(point); side.append(point)
                if not ok or not np.isfinite(value): break
                last,last_chi=sol,float(value); last[j]=fixed
                if value-base>=max(cfg.thresholds): break
                step*=cfg.step_growth
            sides.append(side)
        for target in cfg.thresholds:
            for side in sides:
                crossed=next(((a,b) for a,b in zip(side,side[1:]) if (a.delta_chi2-target)*(b.delta_chi2-target)<=0),None)
                if crossed:
                    a,b=crossed; lo,hi=(a,b) if a.value<b.value else (b,a); seed=np.asarray(a.solution)
                    for _ in range(cfg.refinement_steps):
                        mid=(lo.value+hi.value)/2; sol,val,ok,msg=reoptimize(j,mid,seed); p=ProfilePoint(name,1 if mid>x0[j] else -1,mid,float(val),float(val-base),np.asarray(sol).tolist(),bool(ok),str(msg)); points.append(p)
                        if p.delta_chi2<target: lo=p
                        else: hi=p
                        seed=np.asarray(sol)
        values=[p.value for p in points if p.coordinate==name and p.delta_chi2<=max(cfg.thresholds) and p.success]
        bounds[name]=(min(values+[x0[j]]),max(values+[x0[j]]))
    box=_envelope(tr,bounds,points,cfg,y0)
    return box,{"config":asdict(cfg),"coordinate_names":tr.names,"best_fit_x":x0.tolist(),"best_fit_y":y0.tolist(),"profile_points":[asdict(p) for p in points],"internal_bounds":bounds}

def _envelope(transform,bounds,points,cfg,y0):
    lo=np.array([bounds[n][0] for n in transform.names]); hi=np.array([bounds[n][1] for n in transform.names]); d=len(lo); corners=np.array(np.meshgrid(*[[lo[i],hi[i]] for i in range(d)])).T.reshape(-1,d)
    rng=np.random.default_rng(cfg.seed); cloud=rng.uniform(lo,hi,size=(cfg.envelope_samples,d)); paths=np.array([p.solution for p in points if p.success] or [transform.forward(y0)]); y=transform.inverse(np.vstack((corners,cloud,paths)))
    return {name:(float(np.min(y[:,i])),float(np.max(y[:,i]))) for i,name in enumerate(Y_NAMES)}

def save_profile_box(path,box,diagnostics):
    Path(path).write_text(json.dumps({"box":box,"diagnostics":diagnostics},indent=2)+"\n")
