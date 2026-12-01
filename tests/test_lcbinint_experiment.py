"""Geometry ABI regression checks for the experiment/algebraic_boundary backend."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import moasarc

jax.config.update("jax_enable_x64", True)


@pytest.mark.parametrize("limb", [0.0, 0.45])
def test_mixed_radius_and_moving_separation(limb):
    backend = pytest.importorskip("lcbinint_jax.cpp_backend")
    if (hasattr(backend, "binary_algebraic_boundary_batch_value_jacobian_ffi")
            or not getattr(backend, "cpp_algebraic_boundary_batch_ffi_available", lambda: False)()):
        pytest.skip("requires the experiment batch ABI")

    from moasarc.engines import NativeM1Batch, _resolve_plan

    mask = (True, False, True)
    plan = _resolve_plan("lcbinint", moasarc.EvaluationPlan(
        finite_mask=mask, fixed_limb_darkening=(limb, 0.0),
        value_atol=1e-8, value_rtol=1e-8,
    ))
    geometry = (jnp.array([0.3, 0.32, 0.35]), jnp.array([0.12, 0.16, 0.21]),
                jnp.asarray(0.008), jnp.asarray(0.1), jnp.array([1.12, 1.14, 1.11]))

    def evaluate(args, jacobian):
        return NativeM1Batch._run_geometry("lcbinint", args, mask, plan, jacobian=jacobian)

    result = evaluate(geometry, True)
    np.testing.assert_allclose(result.A, evaluate(geometry, False).A, rtol=3e-7)
    for k in range(len(geometry)):
        def perturbed(step):
            args = list(geometry)
            args[k] = args[k] + step
            return evaluate(args, False).A

        step = 1e-6
        fd = (perturbed(step) - perturbed(-step)) / (2 * step)
        np.testing.assert_allclose(result.J_geom[:, k], fd, rtol=5e-3, atol=2e-4)
    assert result.J_geom[1, 2] == 0
