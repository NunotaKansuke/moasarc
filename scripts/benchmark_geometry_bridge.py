"""Small synchronized CPU connection benchmark; no HMC or precision scan."""
import json
import time
import statistics
import hashlib
import platform
import subprocess
import os
from pathlib import Path
import jax
import jax.numpy as jnp
import numpy as np
import moasarc
from moasarc._geometry import PreparedGeometry

jax.config.update('jax_enable_x64', True)
P = dict(t0=9500.,tE=10.,u0=.2,alpha=.3,s=1.2,q=.1,rho=.01,
         piEN=.1,piEE=.03,g1=.004,g2=.011,g3=.006,
         xi_1=.01,xi_2=.02,period_xa=100.,inc_xa=.4,peri_xa=.3)


def measure(fn, args, n=40):
    start=time.perf_counter()
    first=jax.block_until_ready(fn(*args))
    preparation=time.perf_counter()-start
    assert all(np.isfinite(np.asarray(leaf)).all() for leaf in jax.tree.leaves(first))
    samples=[]
    for _ in range(n):
        start=time.perf_counter()
        jax.block_until_ready(fn(*args))
        samples.append(time.perf_counter()-start)
    return dict(first_seconds=preparation, median_seconds=statistics.median(samples),
                min_seconds=min(samples), repeats=n)


def main():
    model_config=moasarc.MicrolensModel(parallax=True,terrestrial=True,
        orbital_motion='circular',xallarap='circular_elements',t_ref=9500.)
    t=jnp.linspace(9499.5,9500.5,1000)
    start=time.perf_counter()
    geometry=PreparedGeometry(model_config,times=np.asarray(t),
        sky=moasarc.SkyCoord(267.,-34.),site=moasarc.Site('ground',-29.,-70.7))
    report=dict(backend=jax.default_backend(),jax=jax.__version__,epochs_geometry=1000,
                precision='float64', geometry_preparation_seconds=time.perf_counter()-start,
                geometry=measure(geometry.evaluate,(t,*geometry.pack(P))))
    packed = jnp.array([P[name] for name in geometry.names])
    # Match a compiled posterior: fixed data and one packed device parameter
    # vector, rather than Python dispatch of 18 small device buffers.
    fused = jax.jit(lambda p:geometry.evaluate(t,*tuple(p)))
    report['geometry_packed'] = measure(fused,(packed,))
    report['host'] = platform.node()
    report['omp_num_threads'] = os.environ.get('OMP_NUM_THREADS', 'unset')
    report['parameters'] = P
    report['source_hashes'] = {str(p):hashlib.sha256(p.read_bytes()).hexdigest()
        for p in [Path(__file__), *Path('python/moasarc').glob('*.py')]}
    report['source_head'] = subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()
    small=np.array([9499.98,9500.,9500.02])
    import lcbinint._lcbinint as native
    api=native._jax_ir
    report['lcbinint_binary_sha256'] = hashlib.sha256(Path(native.__file__).read_bytes()).hexdigest()
    report['engines']={}
    for engine in ['vbm','lcbinint']:
        event=moasarc.Event(sky=moasarc.SkyCoord(267.,-34.)).add(moasarc.LightCurveData(
            small,np.ones(3),np.ones(3),name='I',site=moasarc.Site('ground',-29.,-70.7)))
        model=moasarc.BayesModel(event=event,microlensing=model_config,engine=engine)
        curve=model._microlensing_terms()[0].curve
        fn=jax.jit(jax.value_and_grad(lambda pi:curve.magnification(small,dict(P,piEN=pi)).sum()))
        api.reset_geometry_cache(False)
        no_cache=measure(fn,(jnp.asarray(.1),))
        api.reset_geometry_cache(True)
        with_cache=measure(fn,(jnp.asarray(.1),))
        report['engines'][engine]=dict(epochs=3,no_cache=no_cache,exact_repeat=with_cache,
                                      cache_info=api.geometry_cache_info() if engine=='lcbinint' else None,
                                      plan=curve.configuration()['plan'])
        # Explicit changed-input sequence: no same-input speed claim here.
        samples=[]
        cached_values=[]
        for pi in np.linspace(.11,.15,40):
            start=time.perf_counter(); value,grad=jax.block_until_ready(fn(jnp.asarray(pi)))
            assert np.isfinite(value) and np.isfinite(grad)
            samples.append(time.perf_counter()-start)
            cached_values.append(np.array([value,grad]))
        report['engines'][engine]['changing_pi_median_seconds']=statistics.median(samples)
        # Matched input sequence with caching disabled measures lookup/miss cost.
        api.reset_geometry_cache(False)
        uncached=[]
        for i,pi in enumerate(np.linspace(.11,.15,40)):
            start=time.perf_counter(); result=jax.block_until_ready(fn(jnp.asarray(pi)))
            assert all(np.isfinite(item) for item in result)
            uncached.append(time.perf_counter()-start)
            np.testing.assert_array_equal(np.asarray(result), cached_values[i])
        report['engines'][engine]['changing_pi_uncached_median_seconds']=statistics.median(uncached)
        report['engines'][engine]['changing_cached_uncached_bitwise_equal']=True
        _, diagnostics = curve.evaluate_with_diagnostics(small,P)
        report['engines'][engine]['representative_status']=np.asarray(diagnostics['status']).tolist()
        # Forward-only native diagnostics can be unavailable; encode null,
        # never a fabricated zero or nonstandard JSON NaN.
        for field in ['value_error','gradient_error']:
            report['engines'][engine]['representative_'+field]=[
                float(v) if np.isfinite(v) else None for v in np.asarray(diagnostics[field])]
    api.reset_geometry_cache(True)
    print(json.dumps(report,indent=2,allow_nan=False))


if __name__=='__main__':
    main()
