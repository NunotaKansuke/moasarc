"""Approximate Roman caustic q_Y with microlux + NumPyro SVI."""
from pathlib import Path
import json
import jax
import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist
from numpyro.infer import SVI, Trace_ELBO
from numpyro.infer.autoguide import AutoLowRankMultivariateNormal
from numpyro.infer.initialization import init_to_value
from numpyro.optim import Adam
from microlux.trajectory_model import make_binary_mag_with_parallax

ROOT=Path('/rogue1_8/nunota/moasarc'); FIXTURE=ROOT/'tests/data/roman_caustic_physical_gulls'; POST=Path('/rogue1_8/nunota/moasarc-laps/runs/psk_gamma_production_20260723_final/posterior.npz')
def main():
    out=ROOT/'runs/microlux_numpyro_svi_caustic';out.mkdir(parents=True,exist_ok=True)
    raw=np.loadtxt(FIXTURE/'roman_caustic_physical/roman_caustic_physical_0_0_9008.det.lc',comments='#'); rows=raw[(raw[:,5]==0)&(raw[:,10]-2450000>11660)&(raw[:,10]-2450000<11668)]
    rows=rows[np.linspace(0,len(rows)-1,128).astype(int)];t=jnp.asarray(rows[:,10]-2450000);f=jnp.asarray(rows[:,1]);e=jnp.asarray(rows[:,2])
    p=np.load(POST);i=np.argmax(p['bridge_log_prob']+p['reference_log_prob']);y=np.asarray(p['theta_samples'][i,:9]);center=jnp.asarray([y[0],np.log(y[1]),y[2],np.log(y[3]),np.log(y[4]),np.log(y[5]),y[6],y[7],y[8]])
    magfn=make_binary_mag_with_parallax(267.34689,-29.910865,11662.)
    def mag(z): return magfn(z[0],z[2],jnp.exp(z[1]),jnp.exp(z[3]),jnp.exp(z[4]),jnp.exp(z[5]),z[6]*180/jnp.pi,z[7],z[8],t,tol=1e-2,default_strategy=(10,20,40))
    A=np.c_[np.asarray(mag(center)),np.ones(len(t))]; fs0,fb0=np.linalg.lstsq(A,np.asarray(f),rcond=None)[0]
    scale=jnp.array([.01,.02,.002,.04,.04,.02,.02,.02,.02])
    def model():
        z=numpyro.sample('z',dist.Normal(center,scale).to_event(1)); fs=numpyro.sample('fs',dist.Normal(fs0,max(abs(fs0)*.3,.1))); fb=numpyro.sample('fb',dist.Normal(fb0,max(abs(fs0)*.3,.1)))
        numpyro.sample('obs',dist.Normal(fs*mag(z)+fb,e),obs=f)
    guide=AutoLowRankMultivariateNormal(model,rank=4,init_loc_fn=init_to_value(values={'z':center,'fs':fs0,'fb':fb0}))
    svi=SVI(model,guide,Adam(1e-3),Trace_ELBO()); state=svi.init(jax.random.key(7)); losses=[]
    for n in range(200):
        state,loss=svi.update(state); losses.append(float(loss))
        if n%25==0: (out/'progress.json').write_text(json.dumps({'step':n,'loss':losses[-1]})+'\n')
    draws=np.asarray(guide.sample_posterior(jax.random.key(8),svi.get_params(state),sample_shape=(4000,))['z']); qy=np.c_[draws[:,0],np.exp(draws[:,1]),draws[:,2],np.exp(draws[:,3]),np.exp(draws[:,4]),np.exp(draws[:,5]),draws[:,6:]]
    post=np.asarray(p['theta_samples'][:,:9]);w=np.asarray(p['weights']);w/=w.sum(); mean=qy.mean(0);sd=qy.std(0); postmean=w@post;posts=np.sqrt(w@((post-postmean)**2));
    np.savez_compressed(out/'svi_qy.npz',samples=qy,loss=np.asarray(losses),center=y)
    summary={'finite_loss':bool(np.isfinite(losses).all()),'loss_initial':losses[0],'loss_final':losses[-1],'n_epochs':len(t),'svi_mean':mean.tolist(),'svi_sd':sd.tolist(),'posterior_mean':postmean.tolist(),'posterior_sd':posts.tolist(),'approximation':'F146 128-epoch; annual parallax; gamma=0; microlux'}
    (out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n');print(json.dumps(summary))
if __name__=='__main__':main()
