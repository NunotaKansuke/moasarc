"""Best-fit-only tempered slice construction of the light-curve q_Y reference."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import json, math, time
from pathlib import Path
import numpy as np

_LOG2PI = np.log(2*np.pi)

def _rows(x, d):
    a=np.asarray(x,float); one=a.ndim==1
    if one: a=a[None]
    if a.ndim != 2 or a.shape[1] != d: raise ValueError(f"expected (n, {d})")
    return a, one

def _lse(a, axis=0):
    m=np.max(a,axis=axis,keepdims=True); return np.squeeze(m+np.log(np.sum(np.exp(a-m),axis=axis,keepdims=True)),axis=axis)

@dataclass(frozen=True)
class TemperedReferenceConfig:
    seed: int=0
    n_temperatures: int=12
    beta_min: float=0.015
    sweeps: int=320
    burn_in: int=80
    thin: int=4
    slice_shrink_steps: int=12
    tail_fraction: float=0.03
    tail_scale: float=5.0
    min_shell_points: int=30
    max_shells: int=6
    neighbor_fraction: float=0.2
    outer_weight_floor: float=0.01
    regularization: float=1e-7

@dataclass
class TemperedDiagnostic:
    beta: float; samples: int; accepted: int; proposed: int; acceptance_rate: float
    swaps_attempted: int; swaps_accepted: int

@dataclass
class ShellDiagnostic:
    lower: float; upper: float; points: int; flow_points: int; validation_log_prob: float
    posterior_mass: float; weight: float=0.0

class CoordinateMap:
    """Physical y <-> unconstrained x; positive coordinates use log by default."""
    def __init__(self, names, bounds=None):
        self.names=tuple(names); self.dimension=len(names); bounds=bounds or {}
        self.kind=[]; self.lo=[]; self.hi=[]
        for name in self.names:
            bound=bounds.get(name) if bounds else None
            if bound and np.isfinite(bound[0]) and np.isfinite(bound[1]): kind="logit"
            elif name in {"tE","rho","q","s","t_E"}: kind="log"
            else: kind="identity"
            self.kind.append(kind); self.lo.append(None if not bound else bound[0]); self.hi.append(None if not bound else bound[1])
    def forward(self,y):
        a,one=_rows(y,self.dimension); out=a.copy()
        for i,k in enumerate(self.kind):
            if k=="log": out[:,i]=np.log(a[:,i])
            elif k=="logit": out[:,i]=np.log((a[:,i]-self.lo[i])/(self.hi[i]-a[:,i]))
        return out[0] if one else out
    def inverse(self,x):
        a,one=_rows(x,self.dimension); out=a.copy()
        for i,k in enumerate(self.kind):
            if k=="log": out[:,i]=np.exp(a[:,i])
            elif k=="logit":
                z=1/(1+np.exp(-a[:,i])); out[:,i]=self.lo[i]+(self.hi[i]-self.lo[i])*z
        return out[0] if one else out
    def log_abs_dx_dy(self,y):
        a,one=_rows(y,self.dimension); z=np.zeros(len(a))
        for i,k in enumerate(self.kind):
            if k=="log": z-=np.log(a[:,i])
            elif k=="logit": z-=np.log(a[:,i]-self.lo[i])+np.log(self.hi[i]-a[:,i])-np.log(self.hi[i]-self.lo[i])
        return float(z[0]) if one else z

class AffineFlow:
    def __init__(self,mean,factor): self.mean=np.asarray(mean); self.factor=np.asarray(factor); self.dimension=len(mean); self.ld=float(np.log(np.diag(factor)).sum())
    @classmethod
    def fit(cls,x,reg):
        mean=np.mean(x,0); cov=np.atleast_2d(np.cov(x,rowvar=False)); cov+=np.eye(x.shape[1])*reg*max(1.,np.max(np.diag(cov)))
        return cls(mean,_chol(cov))
    def sample(self,n,rng): return self.mean+rng.normal(size=(n,self.dimension))@self.factor.T
    def log_prob(self,x):
        a,one=_rows(x,self.dimension); z=np.linalg.solve(self.factor,(a-self.mean).T).T; v=-.5*(self.dimension*_LOG2PI+(z*z).sum(1))-self.ld; return float(v[0]) if one else v

class StudentT(AffineFlow):
    def __init__(self,mean,factor,df=5):
        super().__init__(mean,factor); self.df=df; self.norm=math.lgamma((df+self.dimension)/2)-math.lgamma(df/2)-.5*self.dimension*np.log(df*np.pi)-self.ld
    def sample(self,n,rng): return self.mean+(rng.normal(size=(n,self.dimension))@self.factor.T)/np.sqrt(rng.chisquare(self.df,n)/self.df)[:,None]
    def log_prob(self,x):
        a,one=_rows(x,self.dimension); z=np.linalg.solve(self.factor,(a-self.mean).T).T; v=self.norm-.5*(self.df+self.dimension)*np.log1p((z*z).sum(1)/self.df); return float(v[0]) if one else v

class TemperedShellReference:
    def __init__(self,flows,weights,tail,map_,center,diagnostics,config,tempering): self.flows=tuple(flows); self.weights=np.asarray(weights); self.tail=tail; self.map=map_; self.center=np.asarray(center); self.diagnostics=tuple(diagnostics); self.config=config; self.tempering=tempering; self.dimension=len(center)
    def sample(self,n,rng=None):
        rng=np.random.default_rng() if rng is None else rng; p=np.r_[self.weights*(1-self.config.tail_fraction),self.config.tail_fraction]; c=rng.choice(len(p),n,p=p); x=np.empty((n,self.dimension))
        for i,f in enumerate(self.flows): x[c==i]=f.sample((c==i).sum(),rng)
        x[c==len(self.flows)]=self.tail.sample((c==len(self.flows)).sum(),rng); return self.map.inverse(x)
    def log_prob(self,y):
        a,one=_rows(y,self.dimension); x=self.map.forward(a); v=[np.log(1-self.config.tail_fraction)+np.log(w)+f.log_prob(x) for w,f in zip(self.weights,self.flows)]; v.append(np.log(self.config.tail_fraction)+self.tail.log_prob(x)); out=_lse(np.stack(v))+self.map.log_abs_dx_dy(a); return float(out[0]) if one else out
    def save(self,path):
        p=Path(path); d={"center":self.center,"weights":self.weights,"tail_mean":self.tail.mean,"tail_factor":self.tail.factor,"tail_df":np.asarray(self.tail.df),"names":np.asarray(self.map.names),"kinds":np.asarray(self.map.kind),"lo":np.asarray([np.nan if x is None else x for x in self.map.lo]),"hi":np.asarray([np.nan if x is None else x for x in self.map.hi])}
        for i,f in enumerate(self.flows): d[f"mean_{i}"]=f.mean; d[f"factor_{i}"]=f.factor
        np.savez_compressed(p,**d); p.with_suffix(p.suffix+".json").write_text(json.dumps({"config":asdict(self.config),"shells":[asdict(x) for x in self.diagnostics],"tempering":[asdict(x) for x in self.tempering]},indent=2))

def build_tempered_lightcurve_reference(chi2,y0,*,parameter_names=None,bounds=None,config=None):
    config=TemperedReferenceConfig() if config is None else config; y0=np.asarray(y0,float); names=parameter_names or tuple(f"y_{i}" for i in range(len(y0))); map_=CoordinateMap(names,bounds); x0=map_.forward(y0); base=_eval(chi2,y0[None])[0]
    if not np.isfinite(base): raise ValueError("chi2(y0) must be finite")
    rng=np.random.default_rng(config.seed); factor=_local_factor(lambda x:_eval(chi2,map_.inverse(x)),x0,base,config.regularization)
    betas=np.geomspace(1.,config.beta_min,config.n_temperatures); started=time.perf_counter()
    # The native kernel owns all replica state transitions.  The callback is
    # deliberately the existing vectorized likelihood boundary, so expensive
    # ProcessPoolProblem batches remain unchanged.
    try:
        from ._moasarc import native
        result=native.tempered_directional_slice(lambda rows: _eval(chi2,map_.inverse(rows))-base, x0, factor, betas, config.sweeps, config.burn_in, config.thin, config.slice_shrink_steps, config.seed)
        raw_states=np.asarray(result["states"]); raw_delta=np.asarray(result["delta_chi2"]); x=raw_states.reshape(-1,len(y0)); delta=raw_delta.reshape(-1); calls=int(result["likelihood_calls"]); batches=int(result["batches"]); accepted=np.full(len(betas),int(result["accepted"])//len(betas)); proposed=np.full(len(betas),int(result["proposed"])//len(betas)); sat=int(result["swaps_attempted"]); sacc=int(result["swaps_accepted"])
    except ImportError:
        # Benchmark worktrees may load this file directly while the compiled
        # moasarc package is supplied from a sibling build directory.
        from moasarc._moasarc import native
        result=native.tempered_directional_slice(lambda rows: _eval(chi2,map_.inverse(rows))-base, x0, factor, betas, config.sweeps, config.burn_in, config.thin, config.slice_shrink_steps, config.seed)
        raw_states=np.asarray(result["states"]); raw_delta=np.asarray(result["delta_chi2"]); x=raw_states.reshape(-1,len(y0)); delta=raw_delta.reshape(-1); calls=int(result["likelihood_calls"]); batches=int(result["batches"]); accepted=np.full(len(betas),int(result["accepted"])//len(betas)); proposed=np.full(len(betas),int(result["proposed"])//len(betas)); sat=int(result["swaps_attempted"]); sacc=int(result["swaps_accepted"])
    flows,diags=[],[]; edges=_edges(delta,len(y0),config.max_shells); masses=[]
    for k,(lo,hi) in enumerate(zip(edges[:-1],edges[1:])):
        pts=x[(delta>=lo)&(delta<hi)]
        if len(pts)<2: continue
        nv=max(1,len(pts)//5); train=pts[:-nv] if len(pts)>2 else pts
        if flows:
            prev=x[(delta>=edges[k-1])&(delta<lo)]; train=np.vstack((train,prev[:max(1,int(len(prev)*config.neighbor_fraction))])) if len(prev) else train
        flow=AffineFlow.fit(train,config.regularization); mass=float(np.sum(np.exp(-.5*delta[(delta>=lo)&(delta<hi)]))); flows.append(flow); masses.append(mass); diags.append(ShellDiagnostic(float(lo),float(hi),len(pts),len(train),float(np.mean(flow.log_prob(pts[-nv:]))),mass))
    if not flows: raise RuntimeError("tempered sampler produced no finite shell points")
    weights=np.maximum(masses,np.finfo(float).tiny); weights/=weights.sum();
    if len(weights)>1: weights[1:]=np.maximum(weights[1:],config.outer_weight_floor); weights/=weights.sum()
    for d,w in zip(diags,weights): d.weight=float(w)
    tail=StudentT(x0,factor*config.tail_scale); td=[TemperedDiagnostic(float(b),0,int(a),int(p),float(a/max(p,1)),sat,sacc) for b,a,p in zip(betas,accepted,proposed)]
    return TemperedShellReference(flows,weights,tail,map_,y0,diags,config,td), {"max_delta_chi2":float(np.max(delta)),"likelihood_calls":calls,"batches":batches,"batch_efficiency":calls/max(batches,1),"wall_seconds":time.perf_counter()-started,"shell_edges":edges.tolist()}

def _eval(fn,y):
    a=np.asarray(y,float)
    try:
        z=np.asarray(fn(a),float)
        if z.shape==(len(a),): return z
    except (ValueError,TypeError): pass
    return np.asarray([fn(x) for x in a],float)
def _local_factor(fn,x,base,reg):
    d=len(x); h=np.sqrt(np.finfo(float).eps)*np.maximum(abs(x),1.); target=.5
    for _ in range(6):
        rows=np.vstack([x+np.eye(d)[i]*h[i] for i in range(d)]+[x-np.eye(d)[i]*h[i] for i in range(d)]); v=_eval(fn,rows); q=(np.abs(v[:d]-base)+np.abs(v[d:]-base))/2; h*=np.where(np.isfinite(q)&(q>1e-10),np.clip(np.sqrt(target/q),.2,5.),.2)
    return np.diag(h/np.sqrt(target))
def _chol(c):
    for j in range(8):
        try:return np.linalg.cholesky((c+c.T)/2+np.eye(len(c))*10**j*1e-12)
        except np.linalg.LinAlgError:pass
    raise np.linalg.LinAlgError
def _edges(d,n,maxn):
    first=max(2.,n+2*np.sqrt(2*n)); top=max(first*1.01,float(np.quantile(d,.995))); e=[0.,first]
    while len(e)<maxn and e[-1]<top:e.append(min(top,e[-1]*1.8))
    if e[-1]<=top:e.append(top+1e-9)
    return np.asarray(e)
