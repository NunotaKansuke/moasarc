"""Approximate results, numerical certificates, and reporting are separate."""
from dataclasses import replace
import warnings
import jax
import jax.numpy as jnp
import numpy as np
import pytest
import moasarc

PHYSICAL=dict(t0=0.,tE=1.,u0=.2,alpha=.3,s=1.2,q=.1,rho=.01)

# VBM carries derivatives and has no gradient budget; only lcbinint certifies.
@pytest.mark.parametrize('engine', ['lcbinint'])
def test_default_retains_uncertified_gradient_and_opt_in_warning(engine):
    from lcbinint_jax import cpp_backend
    experiment = not hasattr(cpp_backend, "binary_algebraic_boundary_batch_value_jacobian_ffi")
    epochs = np.array([5.0 if experiment else 0.0])
    plan=moasarc.EvaluationPlan(gradient_atol=1e-30)
    assert plan.strict is False and plan.warn_on_uncertified is False
    def evaluate(selected):
        return moasarc.compile_m1_curve(engine,PHYSICAL,epochs,selected).native(True)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        approximate=evaluate(plan)
    assert not caught
    assert int(approximate.status[0]) == 3
    assert np.isfinite(approximate.A).all() and np.isfinite(approximate.J_geom).all()
    strict=evaluate(replace(plan,strict=True))
    assert int(strict.status[0]) == 3
    np.testing.assert_array_equal(strict.A,approximate.A)
    assert np.isnan(strict.J_geom).all()
    if strict.metadata["abi_version"] == "lcbinint-algebraic-batch-v2":
        assert np.isnan(strict.gradient_error[0])
    else:
        assert strict.gradient_error[0] > plan.gradient_atol
    reporting=replace(plan,warn_on_uncertified=True)
    assert reporting.plan_hash() == plan.plan_hash()
    with pytest.warns(RuntimeWarning,match='GRAD_UNCERTIFIED'):
        reported=evaluate(reporting)
    np.testing.assert_array_equal(reported.A,approximate.A)
    np.testing.assert_array_equal(reported.J_geom,approximate.J_geom)
    # Warning callbacks must work at runtime under JIT, not only at tracing.
    @jax.jit
    def compiled(t0):
        return moasarc.compile_m1_curve(engine,{**PHYSICAL,'t0':t0},jnp.asarray(epochs),reporting).value()
    with pytest.warns(RuntimeWarning,match='GRAD_UNCERTIFIED'):
        jax.jvp(compiled,(jnp.array(0.),),(jnp.array(1.),))[1].block_until_ready()
        jax.effects_barrier()

def test_warning_choice_does_not_change_numeric_identity():
    plan=moasarc.EvaluationPlan()
    assert replace(plan,warn_on_uncertified=True).identity() == plan.identity()
    assert replace(plan,strict=True).plan_hash() != plan.plan_hash()

@pytest.mark.vbm
def test_vbm_value_budget_exceedance_preserves_estimate_and_diagnostics():
    plan=moasarc.EvaluationPlan(value_atol=1e-30,value_rtol=1e-30)
    def evaluate(selected):
        return moasarc.compile_m1_curve('vbm',PHYSICAL,np.array([0.]),selected).native(True)
    approximate=evaluate(plan)
    strict=evaluate(replace(plan,strict=True))
    assert int(approximate.status[0]) == int(strict.status[0]) == 2
    assert np.isfinite(approximate.A).all() and np.isfinite(approximate.J_geom).all()
    assert np.isnan(strict.A).all() and np.isnan(strict.J_geom).all()
    # VBM's first process-local root solve can perturb its sub-picounit error
    # estimate while warming internal polynomial state.  Strictness must
    # preserve the diagnostic numerically; bit identity is not meaningful at
    # this scale.
    np.testing.assert_allclose(
        approximate.value_error, strict.value_error, rtol=0.0, atol=2.0e-13
    )
    np.testing.assert_allclose(
        approximate.gradient_error, strict.gradient_error, rtol=0.0, atol=2.0e-13
    )

@pytest.mark.parametrize('engine',['vbm','lcbinint'])
def test_explicit_time_jvp_matches_negative_t0_shift(engine):
    times=jnp.array([0.,.03,.06])
    plan=moasarc.EvaluationPlan()
    shifted=jax.jit(lambda t:moasarc.compile_m1_curve(engine,PHYSICAL,t,plan).value())
    _,time_derivative=jax.jvp(shifted,(times,),(jnp.ones_like(times),))
    _,t0_derivative=jax.jvp(lambda t0:moasarc.compile_m1_curve(
        engine,{**PHYSICAL,'t0':t0},times,plan).value(),(jnp.array(0.),),(jnp.array(1.),))
    np.testing.assert_allclose(time_derivative,-t0_derivative,rtol=2e-12,atol=2e-12)
