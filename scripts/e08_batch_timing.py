#!/usr/bin/env python3
"""Same-plan warm CPU batch/scalar timing; all compilation is excluded."""
import json
import hashlib
from pathlib import Path
import time
import jax
jax.config.update('jax_enable_x64', True)
import jax.numpy as jnp
import numpy as np
import moasarc

physical=dict(t0=0.,tE=1.,u0=.2,alpha=.3,s=1.2,q=.1,rho=.01)
for engine,c in [('vbm',0.),('lcbinint',.4)]:
    for n in [1,5,257]:
        times=jnp.linspace(0.,.12,n)
        prototype=dict(value_atol=1e-4,value_rtol=1e-4,gradient_atol=3e-4,
            refinement_policy_id='engine-m1-explicit',fallback_policy_id='none',strict=True,
            finite_mask='all_true',fixed_limb_darkening={'c':c,'d':0.})
        curve=moasarc.compile_m1_curve(engine,physical,times,prototype)
        plan=curve.plan
        batch=jax.jit(lambda epochs:moasarc.compile_m1_curve(engine,physical,epochs,plan).value())
        scalar=jax.jit(lambda epoch:moasarc.compile_m1_curve(engine,physical,jnp.reshape(epoch,(1,)),plan).value())
        actual=np.asarray(batch(times))
        expected=np.array([float(scalar(epoch)[0]) for epoch in times])
        np.testing.assert_allclose(actual,expected,rtol=2e-12,atol=2e-12)
        assert np.isfinite(actual).all()
        status=np.asarray(curve.native(True).status)
        assert np.all(status==0),(engine,n,status)
        batch_times=[];scalar_times=[]
        for _ in range(3):
            start=time.perf_counter();batch(times).block_until_ready();batch_times.append(time.perf_counter()-start)
            start=time.perf_counter()
            for epoch in times:scalar(epoch).block_until_ready()
            scalar_times.append(time.perf_counter()-start)
        print(json.dumps({'engine':engine,'N':n,'limb_c':c,'batch_seconds':batch_times,
            'scalar_seconds':scalar_times,'median_scalar_over_batch':float(np.median(scalar_times)/np.median(batch_times)),
            'max_value_difference':float(np.max(np.abs(actual-expected))),
            'all_native_rows_status_ok':bool(np.all(status==0)),
            'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            'native_calls':curve.lowered_native_call_counts('ordinary'),
            'plan_hash':plan.plan_hash(),'source_commit':plan.engine_commit,'native_sha256':plan.native_sha256,
            'measurement':'warm CPU wall time, synchronized, same inputs/precision/tolerances/policy; excludes compilation'}),flush=True)
