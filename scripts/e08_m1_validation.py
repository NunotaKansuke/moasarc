#!/usr/bin/env python3
"""Bounded synthetic M1 evidence; not production posterior acceptance.

Each resolved native adapter feeds MOASARC's proper physical priors and NUTS.
Sample t0, Fs, Fb; fix the other six static-binary parameters and quoted errors.
Independent VBM uniform discs and fixed-node LD integration supply the oracle.
"""
import argparse
from functools import lru_cache
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys
import time
import jax
jax.config.update('jax_enable_x64', True)
import jax.numpy as jnp
import numpy as np
import VBMicrolensing
import moasarc
from moasarc.hmc import NUTS, NUTSConfig

PHYSICAL=dict(t0=0.,tE=1.,u0=.2,alpha=.3,s=1.2,q=.1,rho=.01)
TIMES=np.array([0.,.03,.06,.09,.12])
SIGMA=.03
SEED=260907

@lru_cache(maxsize=256)
def reference_curve(t0,c):
    solver=VBMicrolensing.VBMicrolensing()
    solver.Tol=1e-12;solver.RelTol=1e-12
    nodes,weights=np.polynomial.legendre.leggauss(32)
    result=[]
    for epoch in TIMES:
        tau=epoch-t0
        x=.2*np.sin(.3)-tau*np.cos(.3)
        y=-.2*np.cos(.3)-tau*np.sin(.3)
        def disc(rho):
            return float(solver.BinaryMag(1.2,.1,float(x),float(y),float(rho),1e-12))
        value=(1-c)*disc(.01)
        if c:
            for u,w in zip((nodes+1)/2,weights/2):
                value+=c*w*(1-u*u)*disc(.01*np.sqrt(1-u*u))
            value/=1-c/3
        result.append(value)
    return np.array(result)

def validate_target(engine,c):
    observed=reference_curve(0.,c)+.1+np.random.default_rng(SEED).normal(0.,SIGMA,len(TIMES))
    prototype=dict(value_atol=1e-8,value_rtol=1e-8,gradient_atol=1e-5,
        refinement_policy_id='engine-m1-explicit',fallback_policy_id='none',
        strict=False,finite_mask='all_true',fixed_limb_darkening={'c':c,'d':0.})
    plan=moasarc.compile_m1_curve(engine,PHYSICAL,TIMES,prototype).plan
    model=moasarc.BayesModel(microlensing=moasarc.MicrolensModel())
    model.prior('t0',moasarc.Normal(0.,.01))
    model.prior('Fs',moasarc.LogNormal(1.,1.))
    model.prior('Fb',moasarc.Normal(0.,1.))
    @model.likelihood
    def likelihood(t0,Fs,Fb):
        A=moasarc.compile_m1_curve(engine,{**PHYSICAL,'t0':t0},TIMES,plan).value()
        residual=(jnp.asarray(observed)-Fs*A-Fb)/SIGMA
        return -.5*jnp.sum(residual*residual)-len(TIMES)*math.log(SIGMA*math.sqrt(2*math.pi))
    target=model.compile(initial_values={'t0':0.,'Fs':1.,'Fb':.1})
    assert target.coordinate_names == ('z_t0','z_log_Fs','z_Fb'),target.coordinate_names
    # Independently normalized priors in sampler coordinates: Fs's physical
    # -log(Fs) term cancels exactly one log-chart Jacobian; the t0 affine scale
    # cancels its physical Normal normalization scale. All three become N(0,1).
    def oracle(z):
        residual=(observed-np.exp(z[1])*reference_curve(.01*z[0],c)-z[2])/SIGMA
        return float(-.5*np.dot(z,z)-1.5*np.log(2*np.pi)-.5*np.dot(residual,residual)
                     -len(TIMES)*np.log(SIGMA*np.sqrt(2*np.pi)))
    checks=[]
    for z in [np.array([0.,0.,.1]),np.array([.15,.02,.08]),np.array([-.2,-.01,.12])]:
        actual,gradient=target.value_and_grad(jnp.asarray(z));expected=oracle(z)
        fd=[]
        for h in [1e-3,5e-4,2.5e-4]:
            fd.append([(oracle(z+np.eye(3)[i]*h)-oracle(z-np.eye(3)[i]*h))/(2*h) for i in range(3)])
        fd=np.array(fd);extrap=(4*fd[1:]-fd[:-1])/3
        scaled=np.abs(extrap-np.asarray(gradient))/np.maximum(1.,np.abs(extrap))
        check={'position':z.tolist(),'value':float(actual),'reference_value':expected,
            'gradient':np.asarray(gradient).tolist(),'reference_extrapolates':extrap.tolist(),
            'max_scaled_gradient_difference':float(scaled.max())}
        assert np.isfinite(actual) and np.isfinite(gradient).all(),check
        assert abs(float(actual)-expected)<1e-4,check
        assert np.all(scaled<3e-4),check
        checks.append(check)
    metadata=moasarc.compile_m1_curve(engine,PHYSICAL,TIMES,plan).metadata()
    return target,{'engine':engine,'limb_c':c,'times':TIMES.tolist(),'observed_flux':observed.tolist(),
        'quoted_sigma':SIGMA,'true_Fs':1.,'true_Fb':.1,'fixed_physical':PHYSICAL,
        'sampled_physical':['t0','Fs','Fb'],'priors':{'t0':'Normal(0,0.01)','Fs':'LogNormal(scale=1,sigma=1)','Fb':'Normal(0,1)'},
        'seed':SEED,'metadata':metadata,'posterior_checks':checks,
        'numerical_reporting':'best effort for budget exceedance; structural failures remain invalid; warnings off',
        'comparison_to_attempt02':'same data, priors, tolerances and HMC settings; strict masking disabled by user request and root carriers refined',
        'comparison_to_attempt03':'same best-effort target configuration; complete earlier estimates now retained on failed finer refinement, with uncertified status'}

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--output-dir',type=Path,required=True)
    parser.add_argument('--checks-only',action='store_true')
    parser.add_argument('--engine',choices=['vbm','lcbinint','both'],default='both')
    args=parser.parse_args();args.output_dir.mkdir(parents=True,exist_ok=True)
    for engine,c in [('vbm',0.),('lcbinint',.4)]:
        if args.engine not in (engine,'both'):continue
        print('E08_CHECK_START',engine,flush=True)
        target,evidence=validate_target(engine,c)
        print('E08_POSTERIOR_PASS',engine,flush=True)
        evidence['script_sha256']=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
        evidence['moasarc_commit']=subprocess.check_output(
            ['git','-C',str(Path(__file__).resolve().parents[1]),'rev-parse','HEAD'],text=True).strip()
        evidence['environment']={'python':sys.version,'jax':jax.__version__,'backend':jax.default_backend(),
            'x64':bool(jax.config.jax_enable_x64),'threads':1}
        if not args.checks_only:
            start=time.monotonic()
            result=NUTS(target,NUTSConfig(num_warmup=96,num_samples=96,
                num_chains=2,seed=SEED,target_accept=.9,max_tree_depth=6,dense_mass=True,
                chain_method='sequential',progress_bar=False,max_retries=0,
                pilot_warmup=0,pilot_samples=0)).run()
            evidence['hmc']={'warmup':96,'samples_per_chain':96,'chains':2,
                'max_tree_depth':6,'wall_seconds':time.monotonic()-start,
                'production_seed':SEED+1,
                'diagnostics':result.diagnostics,'parameterization':result.parameterization,
                'finite_positions':bool(np.isfinite(result.sampler_positions).all())}
            np.savez(args.output_dir/f'{engine}-samples.npz',positions=result.sampler_positions,
                     **result.samples,**result.extra_fields)
            # Report certificates separately from finite approximate samples.
            # This audit covers retained draws, not every rejected proposal.
            audit_plan=moasarc.EvaluationPlan(value_atol=1e-8,value_rtol=1e-8,
                gradient_atol=1e-5,strict=False,fixed_limb_darkening={'c':c,'d':0.})
            @jax.jit
            def audit(t0):
                row=moasarc.compile_m1_curve(engine,{**PHYSICAL,'t0':t0},TIMES,audit_plan).native(True)
                return row.status,row.value_error,row.gradient_error
            audited=[audit(float(t0)) for t0 in np.asarray(result.samples['t0']).ravel()]
            codes,counts=np.unique(np.asarray([row[0] for row in audited]),return_counts=True)
            evidence['hmc']['retained_epoch_status_counts']={str(int(k)):int(v) for k,v in zip(codes,counts)}
            evidence['hmc']['retained_max_value_error']=float(np.nanmax([row[1] for row in audited]))
            evidence['hmc']['retained_max_gradient_error']=float(np.nanmax([row[2] for row in audited]))
            evidence['hmc']['certificate_audit_scope']='retained draws only; no claim about all proposals'
            evidence['hmc']['accepted']=(evidence['hmc']['finite_positions'] and result.divergences==0)
            print('E08_HMC_DONE',engine,json.dumps(evidence['hmc']),flush=True)
        evidence['scope']='bounded synthetic integration smoke; not full seven-parameter recovery or production-prior acceptance'
        so=Path(VBMicrolensing.__file__).resolve().parent/'VBMicrolensing.so'
        evidence['independent_reference']={'path':str(so),'sha256':hashlib.sha256(so.read_bytes()).hexdigest(),'version':VBMicrolensing.__version__}
        (args.output_dir/f'{engine}-validation.json').write_text(json.dumps(evidence,indent=2)+'\n')
        # Persist rejected attempts as well as successful ones.
        if not args.checks_only:
            assert evidence['hmc']['accepted'],evidence['hmc']

if __name__=='__main__':main()
