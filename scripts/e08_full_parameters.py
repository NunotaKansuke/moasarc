"""Matched existing seven-parameter problem: legacy vs explicit M1."""
import argparse,importlib.util,importlib,json,time,hashlib
from pathlib import Path
import numpy as np
import jax,jax.numpy as jnp
jax.config.update('jax_enable_x64',True)
import moasarc,VBMicrolensing
from moasarc.hmc import NUTS,NUTSConfig

p=argparse.ArgumentParser();p.add_argument('--engine',choices=['legacy','m1'],required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--checks-only',action='store_true');p.add_argument('--exploratory',action='store_true')
a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False)
source=Path(__file__).resolve().parents[2]/'lcbinint/tests/diagnostics/jax_ir/benchmark_hmc_multidim.py'
spec=importlib.util.spec_from_file_location('existing_multidim',source);b=importlib.util.module_from_spec(spec);spec.loader.exec_module(b)
cfg=b.configurations(9)[('binary','smooth')];problem=b.make_problem('binary',cfg,260907)
plan=moasarc.EvaluationPlan(value_atol=1e-4,value_rtol=1e-4,gradient_atol=3e-4,fixed_limb_darkening={'c':.4,'d':0.})
def physical(w):
    q=b.decode(problem['truth_vector']+problem['whitener']@w,cfg['truth'],problem['names'])
    public={k:q[k] for k in ['t0','tE','u0','s','rho']}
    public.update(alpha=-q['alpha'],q=1/q['q'])
    return public
def predict(w):
    if a.engine=='legacy':return problem['predict'](w)
    return moasarc.compile_m1_curve('lcbinint',physical(w),cfg['times'],plan).value()
model=moasarc.BayesModel(microlensing=moasarc.MicrolensModel())
for i in range(7):model.prior('w'+str(i),moasarc.Normal(0.,3.))
@model.likelihood
def likelihood(values):
    w=jnp.stack([values['w'+str(i)] for i in range(7)])
    residual=(predict(w)-problem['observed'])/b.NOISE_SIGMA
    return -.5*jnp.sum(residual**2)-9*jnp.log(b.NOISE_SIGMA*jnp.sqrt(2*jnp.pi))
target=model.compile(initial_values={'w'+str(i):0. for i in range(7)})
def decode_z(z):
    decoded=target.decode(jnp.asarray(z));return np.array([decoded['w'+str(i)] for i in range(7)])
solver=VBMicrolensing.VBMicrolensing();solver.Tol=1e-12;solver.RelTol=1e-12
def oracle(z):
    from scipy.integrate import quad
    w=decode_z(z);q={k:float(v) for k,v in physical(w).items()}
    result=[]
    for t in np.asarray(cfg['times']):
        tau=(t-q['t0'])/q['tE'];x=q['u0']*np.sin(q['alpha'])-tau*np.cos(q['alpha']);y=-q['u0']*np.cos(q['alpha'])-tau*np.sin(q['alpha'])
        def disc(rho):return solver.BinaryMag(q['s'],q['q'],x,y,float(rho),1e-12)
        # Fixed 16/32/64/128-node radial quadrature failed to converge at
        # this source's caustic. Adapt the independent value reference,
        # never the HMC target or its derivative.
        radial,error=quad(lambda u:(1-u*u)*disc(q['rho']*np.sqrt(1-u*u)),
                          0.,1.,epsabs=1e-9,epsrel=1e-9,limit=150)
        if not np.isfinite(radial) or not np.isfinite(error):
            raise RuntimeError('independent radial reference failed')
        value=.6*disc(q['rho'])+.4*radial
        result.append(value/(1-.4/3))
    residual=(np.array(result)-np.asarray(problem['observed']))/b.NOISE_SIGMA
    # MOASARC maps these seven Normal(0,3) priors to z~N(0,1).
    np.testing.assert_allclose(w,3*np.asarray(z),rtol=0,atol=1e-15)
    return -.5*np.dot(z,z)-3.5*np.log(2*np.pi)-.5*np.dot(residual,residual)-9*np.log(b.NOISE_SIGMA*np.sqrt(2*np.pi))
evidence=dict(engine=a.engine,source=str(source),source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),names=problem['names'],truth=cfg['truth'],times=np.asarray(cfg['times']).tolist(),observed=np.asarray(problem['observed']).tolist(),whitener=np.asarray(problem['whitener']).tolist(),prior='same induced joint prior as existing benchmark: w~N(0,3I); all seven physical parameters vary',config=dict(warmup=64,samples=64,chains=2,seed=260907,production_seed=260908,depth=6,target_accept=.9),checks=[])
from moasarc.engines import _runtime_provenance
import lcbinint, lcbinint._lcbinint as lc_native
commit, native_sha, build_id = _runtime_provenance(lc_native, source_module=lcbinint)
evidence['runtime'] = dict(lcbinint_commit=commit, native_sha256=native_sha, native_build_id=build_id, jax=jax.__version__, precision='float64', backend=jax.default_backend())
evidence['scientific_acceptance'] = False
evidence['exploratory'] = a.exploratory
if a.exploratory:
    # The 32-node disc oracle is demonstrably unconverged at this caustic.
    # Diagnose HMC on the implemented target, without claiming an independent
    # gradient certificate. Keep the original failed reference check intact.
    z=np.zeros(7); value, gradient=target.value_and_grad(jnp.asarray(z))
    evaluate=jax.jit(target.log_density)
    estimates=[]
    for h in [2e-4,1e-4,5e-5]:
        estimates.append([(float(evaluate(z+np.eye(7)[i]*h))-float(evaluate(z-np.eye(7)[i]*h)))/(2*h) for i in range(7)])
    estimates=np.asarray(estimates); extrap=(4*estimates[1:]-estimates[:-1])/3
    scaled=abs(extrap-np.asarray(gradient))/np.maximum(1,abs(extrap))
    evidence['checks'].append(dict(kind='same-target FD, NOT independent acceptance',value=float(value),gradient=np.asarray(gradient).tolist(),fd=estimates.tolist(),max_scaled_error=float(scaled.max())))
    (a.output/'checks.json').write_text(json.dumps(evidence,indent=2))
    print('EXPLORATORY_CHECK',json.dumps(evidence['checks'][-1]),flush=True)
    assert np.isfinite(value) and np.isfinite(gradient).all()
    if a.engine == 'm1': assert np.all(scaled<3e-4)
    # Legacy FD disagreement is retained; this is not scientific acceptance.
for z in ([] if a.exploratory else [np.zeros(7),np.linspace(-.05,.05,7)]):
    value,gradient=target.value_and_grad(jnp.asarray(z));fd=[]
    for h in [2e-4,1e-4,5e-5]:
        fd.append([(oracle(z+np.eye(7)[i]*h)-oracle(z-np.eye(7)[i]*h))/(2*h) for i in range(7)])
    fd=np.array(fd);extrap=(4*fd[1:]-fd[:-1])/3
    scaled=abs(extrap-np.asarray(gradient))/np.maximum(1,abs(extrap));ref=oracle(z)
    row=dict(z=z.tolist(),value=float(value),reference=ref,gradient=np.asarray(gradient).tolist(),max_scaled_error=float(scaled.max()),finite=bool(np.isfinite(value) and np.isfinite(gradient).all()))
    evidence['checks'].append(row);print('CHECK',json.dumps(row),flush=True)
    (a.output/'checks.json').write_text(json.dumps(evidence,indent=2))
    # Preserve failures rather than interpreting a completed sampler as proof.
    if a.engine=='m1':assert row['finite'] and abs(float(value)-ref)<1e-4 and np.all(scaled<3e-4),row
if a.checks_only:raise SystemExit(0)
util=importlib.import_module('numpyro.infer.hmc_util');original=util._build_basetree
stream=(a.output/'leapfrog.jsonl').open('w',buffering=1);counter=0
def record(state,result,step,mass,e0,energy,div):
    global counter
    row=dict(index=counter,before=jax.tree.map(lambda x:np.asarray(x).tolist(),state),after=jax.tree.map(lambda x:np.asarray(x).tolist(),result),signed_step=float(step),inverse_mass=np.asarray(mass).tolist(),initial_energy=float(e0),energy=float(energy),divergent=bool(div))
    stream.write(json.dumps(row)+'\n');counter+=1
    if bool(div):print('DIVERGENT',json.dumps(row),flush=True)
def traced(update,kinetic,z,r,g,mass,step,right,e0,max_delta):
    def observe(h,m,state):
        result=update(h,m,state);energy=result.potential_energy+kinetic(m,result.r);delta=energy-e0
        jax.debug.callback(record,state,result,h,m,e0,energy,jnp.isnan(delta)|(delta>max_delta),ordered=True)
        return result
    return original(observe,kinetic,z,r,g,mass,step,right,e0,max_delta)
util._build_basetree=traced
start=time.monotonic()
r=NUTS(target,NUTSConfig(num_warmup=64,num_samples=64,num_chains=2,seed=260907,target_accept=.9,max_tree_depth=6,dense_mass=True,chain_method='sequential',progress_bar=False,max_retries=0,pilot_warmup=0,pilot_samples=0)).run()
jax.effects_barrier();stream.close()
np.savez(a.output/'samples.npz',positions=r.sampler_positions,**r.samples,**r.extra_fields)
evidence.update(diagnostics=r.diagnostics,wall_seconds=time.monotonic()-start,steps=counter,finite_positions=bool(np.isfinite(r.sampler_positions).all()),script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
(a.output/'result.json').write_text(json.dumps(evidence,indent=2));print('DONE',json.dumps(evidence['diagnostics']),flush=True)
