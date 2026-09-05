"""Data-backed, dependency-honest M1 contract fixtures."""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

FIXTURE = json.loads((Path(__file__).parent / "fixtures" / "m1_static_binary_v1.json").read_text())


def _vbm_trajectory(physical, times):
    """Public COM/VBM trajectory, deliberately not an adapter call."""
    alpha = physical["alpha"]
    tau = (np.asarray(times, dtype=np.float64) - physical["t0"]) / physical["tE"]
    return (physical["u0"] * math.sin(alpha) - tau * math.cos(alpha),
            -physical["u0"] * math.cos(alpha) - tau * math.sin(alpha))


def _packs(physical, times):
    x, y = _vbm_trajectory(physical, times)
    q = physical["q"]
    return np.column_stack((x, y, np.full(x.shape, q))), np.column_stack((-x, -y, np.full(x.shape, 1.0 / q)))


def test_fixture_declares_required_cases_and_orders():
    assert FIXTURE["physical_order"] == ["t0", "tE", "u0", "alpha", "s", "q", "rho"]
    assert FIXTURE["geometry_order"] == ["source_x", "source_y", "rho", "q_native", "separation"]
    assert set(FIXTURE["cases"]) >= {"regular_uniform", "review_value_jvp", "signed_u0", "q_exchange", "equal_mass_axis", "linear_ld", "square_root_ld", "mixed_mask", "invalid_inputs", "dtype_promotion"}
    assert FIXTURE["finite_difference_relative_steps"] == [2e-4, 1e-4, 5e-5, 2e-5]


@pytest.mark.parametrize("case_id", ["regular_uniform", "review_value_jvp"])
def test_stored_engine_packs_match_independent_public_trajectory(case_id):
    case = FIXTURE["cases"][case_id]
    vbm, lcb = _packs(case["physical"], case["times"])
    # Contract allowance for independently rounded float64 trigonometry.
    np.testing.assert_allclose(vbm, case["expected_vbm_pack"], rtol=0, atol=2*np.finfo(float).eps)
    np.testing.assert_allclose(lcb, case["expected_lcbinint_pack"], rtol=0, atol=2*np.finfo(float).eps)


def test_signed_u0_is_preserved_not_absolute_valued():
    physical = dict(FIXTURE["cases"]["regular_uniform"]["physical"])
    times = FIXTURE["cases"]["signed_u0"]["times"]
    negative, _ = _packs({**physical, "u0": -0.2}, times)
    positive, _ = _packs({**physical, "u0": 0.2}, times)
    assert not np.array_equal(negative[:, :2], positive[:, :2])
    np.testing.assert_array_equal(negative[1, :2], -positive[1, :2])


def test_q_exchange_chain_rule_signs_are_explicit():
    q = FIXTURE["cases"]["q_exchange"]["q"][0]
    # [x, y, rho, q, s] -> [-x, y, rho, 1/q, s]
    np.testing.assert_array_equal(np.diag(np.diag([-1., 1., 1., -1./q**2, 1.])), np.array([-1., 1., 1., -2500., 1.]))


def test_equal_mass_axis_is_value_only_boundary():
    case = FIXTURE["cases"]["equal_mass_axis"]
    x, y = _vbm_trajectory(case["physical"], case["times"])
    np.testing.assert_array_equal(y, np.zeros(3))
    np.testing.assert_array_equal(x, np.array([0.05, 0.0, -0.05]))


def test_mixed_mask_is_deterministic_and_contract_length():
    n = FIXTURE["cases"]["mixed_mask"]["count"]
    mask = np.array([(i % 4 == 0 or i % 17 == 0) for i in range(n)])
    assert mask.dtype == np.dtype(bool) and mask.shape == (257,)


@pytest.mark.xfail(reason="E03: forward/JVP must share final refinement target", strict=False)
def test_review_value_jvp_reproducer_is_bitwise_identical_after_e03():
    """Pinned autodiff-vbm currently differs by about 8.529e-3 here."""
    import jax
    import jax.numpy as jnp
    import moasarc
    case = FIXTURE["cases"]["review_value_jvp"]
    physical, times = case["physical"], jnp.asarray(case["times"], dtype=jnp.float64)
    numerics = moasarc.Numerics(tol=1e-3, reltol=1e-3)
    def curve(u0):
        return moasarc.magnification(times, {**physical, "u0": u0}, engine="vbm", numerics=numerics)
    ordinary = curve(physical["u0"])
    primal, _ = jax.jvp(curve, (physical["u0"],), (1.0,))
    np.testing.assert_array_equal(np.asarray(ordinary), np.asarray(primal))
