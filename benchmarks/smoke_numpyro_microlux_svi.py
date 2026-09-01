"""Canary: NumPyro SVI over a differentiable microlux caustic likelihood."""
from pathlib import Path
import json
import traceback
import jax
import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist
from numpyro.infer.autoguide import AutoLowRankMultivariateNormal
from numpyro.infer import SVI, Trace_ELBO
from numpyro.optim import Adam
from microlux.trajectory_model import make_binary_mag_with_parallax

ROOT=Path('/rogue1_8/nunota/moasarc')
FIXTURE=ROOT/'tests/data/roman_caustic_physical_gulls'

def main():
    output=ROOT/'runs/microlux_numpyro_svi_smoke.json'; output.parent.mkdir(exist_ok=True)
    status={"stage":"start"}
    def save(stage, **values):
        status.update(stage=stage, **values); output.write_text(json.dumps(status,indent=2)+"\n")
    raw=np.loadtxt(FIXTURE/'roman_caustic_physical/roman_caustic_physical_0_0_9008.det.lc',comments='#')
    # F146, anomaly window, fixed shape keeps XLA compilation bounded.
    rows=raw[(raw[:,5]==0)&(raw[:,10]-2450000>11660)&(raw[:,10]-2450000<11668)][:32]
    t=jnp.asarray(rows[:,10]-2450000); flux=jnp.asarray(rows[:,1]); err=jnp.asarray(rows[:,2])
    truth=json.loads((FIXTURE/'physical_truth.json').read_text())['vbm_binary_light_curve_kepler']; d=dict(zip(truth['parameter_order'],truth['values']))
    center=jnp.array([d['t0_reduced_jd'],np.log(np.exp(d['log_tE_days'])),d['u0'],np.log(np.exp(d['log_rho'])),np.log(np.exp(d['log_q'])),np.log(np.exp(d['log_s'])),d['alpha_rad'],d['piEN'],d['piEE']])
    mag_fn=make_binary_mag_with_parallax(267.34689,-29.910865,11662.)
    def prediction(z):
        return mag_fn(z[0],z[2],jnp.exp(z[1]),jnp.exp(z[3]),jnp.exp(z[4]),jnp.exp(z[5]),z[6]*180/jnp.pi,z[7],z[8],t,tol=1e-2,default_strategy=(10,20,40))
    try:
        mag=prediction(center); mag.block_until_ready(); save("magnification", finite=bool(jnp.isfinite(mag).all()), n_epochs=len(rows))
        gradient=jax.grad(lambda z:jnp.sum(prediction(z)))(center); gradient.block_until_ready(); save("gradient", finite=bool(jnp.isfinite(gradient).all()))
    except Exception as exc:
        save("failed", error=repr(exc), traceback=traceback.format_exc()); raise
    def model():
        z=numpyro.sample('z',dist.Normal(center,jnp.array([.02,.03,.003,.08,.08,.03,.03,.03,.03])).to_event(1))
        mag=prediction(z)
        # Linear flux nuisance terms remain differentiable and are inferred.
        fs=numpyro.sample('fs',dist.LogNormal(0.,.5)); fb=numpyro.sample('fb',dist.Normal(0.,.5))
        numpyro.sample('obs',dist.Normal(fs*mag+fb,err),obs=flux)
    guide=AutoLowRankMultivariateNormal(model,rank=4); svi=SVI(model,guide,Adam(2e-3),Trace_ELBO())
    try:
        state=svi.init(jax.random.key(20260724)); save("svi_initialized")
        state,loss=svi.update(state); jax.block_until_ready(loss); save("svi_one_update", elbo_loss=float(loss), finite=bool(np.isfinite(loss)))
    except Exception as exc:
        save("failed", error=repr(exc), traceback=traceback.format_exc()); raise
    print(json.dumps(status))
if __name__=='__main__':main()
