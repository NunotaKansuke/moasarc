"""Select a finite-source microlux contour strategy before running SVI."""
from pathlib import Path
import json
import jax
import jax.numpy as jnp
import numpy as np
from microlux.trajectory_model import make_binary_mag_with_parallax

ROOT=Path('/rogue1_8/nunota/moasarc'); FIX=ROOT/'tests/data/roman_caustic_physical_gulls'; POST=Path('/rogue1_8/nunota/moasarc-laps/runs/psk_gamma_production_20260723_final/posterior.npz')
def main():
    out=ROOT/'runs/microlux_caustic_validation.json'; raw=np.loadtxt(FIX/'roman_caustic_physical/roman_caustic_physical_0_0_9008.det.lc',comments='#')
    rows=raw[(raw[:,5]==0)&(raw[:,10]-2450000>11660)&(raw[:,10]-2450000<11668)]; rows=rows[np.linspace(0,len(rows)-1,64).astype(int)]
    t=jnp.asarray(rows[:,10]-2450000); f=np.asarray(rows[:,1]); err=np.asarray(rows[:,2]); p=np.load(POST); i=np.argmax(p['bridge_log_prob']+p['reference_log_prob']); y=np.asarray(p['theta_samples'][i,:9]); z=jnp.asarray([y[0],np.log(y[1]),y[2],np.log(y[3]),np.log(y[4]),np.log(y[5]),y[6],y[7],y[8]])
    fn=make_binary_mag_with_parallax(267.34689,-29.910865,11662.); results=[]
    for strategy in ((10,20,40),(30,30,60,120,240),(60,120,240,480,960)):
        def mag(x): return fn(x[0],x[2],jnp.exp(x[1]),jnp.exp(x[3]),jnp.exp(x[4]),jnp.exp(x[5]),x[6]*180/jnp.pi,x[7],x[8],t,tol=1e-3,retol=1e-4,default_strategy=strategy)
        a=np.asarray(mag(z)); grad=np.asarray(jax.grad(lambda x:jnp.sum(mag(x)))(z)); A=np.c_[a,np.ones(len(a))]; coef=np.linalg.lstsq(A,f,rcond=None)[0]; chi2=float(np.sum(((f-A@coef)/err)**2)); results.append({'strategy':strategy,'finite_magnification':bool(np.isfinite(a).all()),'finite_gradient':bool(np.isfinite(grad).all()),'profile_chi2':chi2,'max_magnification':float(a.max())})
        out.write_text(json.dumps({'status':'running','results':results},indent=2)+'\n')
    out.write_text(json.dumps({'status':'complete','n_epochs':len(t),'results':results},indent=2)+'\n'); print(out.read_text())
if __name__=='__main__':main()
