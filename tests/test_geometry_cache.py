"""Actual native reuse must preserve the full value/Jacobian contract."""
import jax
import numpy as np
import pytest
from moasarc import EvaluationPlan, NativeM1Batch

jax.config.update('jax_enable_x64', True)
P = dict(t0=0., tE=1., u0=.2, alpha=.3, s=1.2, q=.1, rho=.01)
T = np.array([-.02, 0., .02])


def test_native_cache_keys_cover_geometry_tolerances_profile_and_policy():
    import lcbinint._lcbinint as native
    api = native._jax_ir
    if not hasattr(api, "reset_geometry_cache"):
        pytest.skip("the integration ABI exposes worker cache counters")
    api.reset_geometry_cache(False)
    plan = EvaluationPlan()
    def evaluate(p=P, plan=plan):
        r = NativeM1Batch.value_jacobian_f64_v1('lcbinint', p, T, plan)
        jax.block_until_ready(r.A)
        return r
    cold = evaluate()
    api.reset_geometry_cache(True)
    first = evaluate()
    second = evaluate()
    assert api.geometry_cache_info()['hits'] >= len(T)
    for result in [first, second]:
        for field in ['A','J_geom','status','value_error','gradient_error']:
            np.testing.assert_array_equal(getattr(result, field), getattr(cold, field))
    # Changed rows must be solved again; exact-key reuse must not be proximity reuse.
    changed = [(dict(P, **{name:P[name]+.001}), plan) for name in ('t0','u0','s','rho','q')]
    changed += [(P, EvaluationPlan(value_atol=2e-4)), (P, EvaluationPlan(value_rtol=2e-4)),
                (P, EvaluationPlan(gradient_atol=2e-4)),
                (P, EvaluationPlan(fixed_limb_darkening=(.4,0.))),
                (P, EvaluationPlan(fixed_limb_darkening=(.4,.1)))]
    for p, controls in changed:
        before = api.geometry_cache_info()['misses']
        cached = evaluate(p, controls)
        assert api.geometry_cache_info()['misses'] >= before + len(T)
        api.reset_geometry_cache(False)
        reference = evaluate(p, controls)
        np.testing.assert_array_equal(cached.A, reference.A)
        np.testing.assert_array_equal(cached.J_geom, reference.J_geom)
        api.reset_geometry_cache(True)
    api.reset_geometry_cache(True)


def test_native_cache_is_bounded_and_reset_reaches_worker_threads():
    from concurrent.futures import ThreadPoolExecutor
    import lcbinint._lcbinint as native
    api = native._jax_ir
    if not hasattr(api, "reset_geometry_cache"):
        pytest.skip("the integration ABI exposes worker cache counters")
    api.reset_geometry_cache(True)
    def run(_):
        result = NativeM1Batch.value_jacobian_f64_v1('lcbinint', P, T, EvaluationPlan())
        return np.asarray(result.A)
    with ThreadPoolExecutor(max_workers=2) as pool:
        outputs = list(pool.map(run, range(4)))
    for output in outputs[1:]:
        np.testing.assert_array_equal(output, outputs[0])
    assert api.geometry_cache_info()['capacity_per_worker'] == 1024
    api.reset_geometry_cache(False)
    before = api.geometry_cache_info()['hits']
    run(0)
    assert api.geometry_cache_info()['hits'] == before
    api.reset_geometry_cache(True)
