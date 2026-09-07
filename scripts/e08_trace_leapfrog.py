"""Observe each actual NUTS leapfrog without changing its arithmetic or RNG."""
import sys, json, importlib, hashlib, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import e08_m1_validation as validation
import jax
import numpy as np
from moasarc.hmc import NUTS, NUTSConfig
util = importlib.import_module('numpyro.infer.hmc_util')
original = util._build_basetree
out = Path(sys.argv[1])
out.mkdir(parents=True, exist_ok=False)
stream = (out/'leapfrog.jsonl').open('w', buffering=1)
counter = 0
started = time.monotonic()
# before[2] is the trajectory's initial TOTAL energy (NumPyro placeholder),
# not the potential at before[0]. after is (z, r, potential, grad_potential).
def serialize(x):
    return jax.tree.map(lambda a: np.asarray(a).tolist(), x)
def record(before, after, mass, step, initial, energy, divergent):
    global counter
    row = dict(index=counter, before=serialize(before), after=serialize(after),
               inverse_mass=serialize(mass), signed_step=float(step),
               initial_energy=float(initial), energy=float(energy),
               delta_energy=float(energy-initial), divergent=bool(divergent))
    stream.write(json.dumps(row)+'\n')
    if bool(divergent):
        print('DIVERGENT_LEAPFROG', json.dumps(row), flush=True)
    counter += 1
def traced(vv_update, kinetic_fn, z, r, z_grad, inverse_mass_matrix,
           step_size, going_right, energy_current, max_delta_energy):
    def update(step, mass, state):
        result = vv_update(step, mass, state)
        energy = result.potential_energy + kinetic_fn(mass, result.r)
        delta = energy-energy_current
        jax.debug.callback(record, state, result, mass, step, energy_current,
                           energy, (~jax.numpy.isfinite(delta)) | (delta > max_delta_energy), ordered=True)
        return result
    return original(update, kinetic_fn, z, r, z_grad, inverse_mass_matrix,
                    step_size, going_right, energy_current, max_delta_energy)
util._build_basetree = traced
target, evidence = validation.validate_target('lcbinint', .4)
result = NUTS(target, NUTSConfig(num_warmup=96,num_samples=96,num_chains=2,
    seed=validation.SEED,target_accept=.9,max_tree_depth=6,dense_mass=True,
    chain_method='sequential',progress_bar=False,max_retries=0,
    pilot_warmup=0,pilot_samples=0)).run()
jax.effects_barrier()
stream.close()
np.savez(out/'samples.npz',positions=result.sampler_positions,**result.samples,**result.extra_fields)
(out/'summary.json').write_text(json.dumps(dict(diagnostics=result.diagnostics, steps=counter, evidence=evidence, wall_seconds=time.monotonic()-started,
    script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    numpyro_version=importlib.import_module('numpyro').__version__, jax_version=jax.__version__,
    configuration=dict(warmup=96,samples=96,chains=2,seed=validation.SEED,production_seed=validation.SEED+1,
                       target_accept=.9,max_tree_depth=6,dense_mass=True,max_retries=0),
    finite_positions=bool(np.isfinite(result.sampler_positions).all())),indent=2))
print('TRACE_DONE', counter, result.diagnostics, flush=True)
