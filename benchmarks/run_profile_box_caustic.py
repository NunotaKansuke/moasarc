"""Profile-likelihood physical box for the Roman planetary-caustic event."""
from __future__ import annotations
import argparse, importlib.util, json, sys
from pathlib import Path
import numpy as np

REPO=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(REPO / "benchmarks"))
from run_laps_caustic_reference_comparison import (POSTERIOR, Y_NAMES, _driver, build_lightcurve_slice_model)

def _profile_module():
    spec=importlib.util.spec_from_file_location("profile_box",REPO/"python/moasarc/profile_box.py"); m=importlib.util.module_from_spec(spec);sys.modules[spec.name]=m;spec.loader.exec_module(m);return m

def main():
    ap=argparse.ArgumentParser();ap.add_argument("--output",type=Path,default=REPO/"runs/profile_box_caustic_20260724");ap.add_argument("--workers",type=int,default=12);ap.add_argument("--iterations",type=int,default=24);ap.add_argument("--seed",type=int,default=20260724);args=ap.parse_args();args.output.mkdir(parents=True,exist_ok=True)
    import moasarc
    from moasarc.parallel import ProcessPoolProblem
    profile=_profile_module(); driver=_driver(); post=np.load(POSTERIOR); score=post["bridge_log_prob"]+post["reference_log_prob"]; y0=np.asarray(post["theta_samples"][np.argmax(score),:9],float)
    pool=ProcessPoolProblem(build_lightcurve_slice_model,n_workers=args.workers,worker_cpu_count=1).warmup()
    boxes={"t0":(driver._truth()["t0"]-1,driver._truth()["t0"]+1),"tE":(15,45),"u0":(.005,.1),"rho":(.0008,.008),"q":(1e-4,1e-2),"s":(.6,1.4),"alpha":(-.5,.5),"piEN":(-.5,.5),"piEE":(-.5,.5)}
    tr=profile.InvariantCoordinates()
    # Conservative independent internal bounds, used only by the optimizer;
    # the likelihood still enforces the physical model domain.
    xb=np.array([[boxes["t0"][0],boxes["t0"][1]],[np.log(15),np.log(45)],[np.log(15*.0008),np.log(45*.008)],[np.log(15*.005),np.log(45*.1)],[np.log(15*np.sqrt(1e-4)),np.log(45*np.sqrt(1e-2))],[np.log(.6),np.log(1.4)],[-.5,.5],[-.5,.5],[-.5,.5]])
    def chi2(y):
        a=np.atleast_2d(np.asarray(y,float)); lp=np.asarray(pool.log_prob_batch(a.tolist()),float); out=np.full(len(a),np.inf);out[np.isfinite(lp)]=-2*lp[np.isfinite(lp)];return float(out[0]) if np.asarray(y).ndim==1 else out
    def reopt(j,fixed,start):
        keep=[i for i in range(9) if i!=j]
        class Fixed:
            dimension=8
            optimizer_bounds=[tuple(xb[i]) for i in keep]
            def n_params(self): return 8
            def log_prob(self,z): return float(self.log_prob_batch([z])[0])
            def log_prob_batch(self,zs):
                full=np.tile(start,(len(zs),1));full[:,j]=fixed;full[:,keep]=np.asarray(zs); vals=chi2(tr.inverse(full));return (-.5*vals).tolist()
        init=np.clip(np.asarray(start)[keep],xb[keep,0],xb[keep,1]); result=moasarc.optimize.CMAES(init,sigma=.002,max_iterations=args.iterations,seed=args.seed+j).maximize(Fixed()); full=np.asarray(start).copy();full[j]=fixed;full[keep]=result.position
        # A bounded CMA-ES profile point is useful even if its deliberately
        # short generation budget has not met its convergence tolerance.
        return full,float(-2*result.value),bool(np.isfinite(result.value)),result.message
    try:
        # Coarse continuation is deliberately bounded for the expensive real
        # light curve; crossed thresholds are subsequently refined.
        cfg=profile.ProfileBoxConfig(seed=args.seed,max_steps=18,refinement_steps=3,envelope_samples=2048)
        box,diag=profile.build_profile_box(chi2,y0,reopt,config=cfg);profile.save_profile_box(args.output/"profile_box.json",box,diag)
    finally: pool.shutdown()
    posterior=np.asarray(post["theta_samples"][:,:9]); coverage={n:float(np.mean((posterior[:,i]>=box[n][0])&(posterior[:,i]<=box[n][1]))) for i,n in enumerate(Y_NAMES)}
    (args.output/"summary.json").write_text(json.dumps({"box":box,"posterior_coverage":coverage,"manual_box":boxes},indent=2)+"\n");print(json.dumps({"box":box,"posterior_coverage":coverage},indent=2))
if __name__=="__main__":main()
