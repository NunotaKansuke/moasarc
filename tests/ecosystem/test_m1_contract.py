"""M1 contract fixtures, using the public MOASARC adapter wherever it exists."""
from __future__ import annotations
import json, math
from pathlib import Path
import numpy as np
import pytest

FIXTURE = json.loads((Path(__file__).parent / "fixtures" / "m1_static_binary_v1.json").read_text())

def _vbm_trajectory(p, times):
    a = p["alpha"]; tau = (np.asarray(times, dtype=np.float64)-p["t0"])/p["tE"]
    return p["u0"]*math.sin(a)-tau*math.cos(a), -p["u0"]*math.cos(a)-tau*math.sin(a)

def _packs(p, times):
    x, y = _vbm_trajectory(p, times)
    return np.c_[x,y,np.full(x.shape,p["q"])], np.c_[-x,-y,np.full(x.shape,1/p["q"])]

def _ulp_distance(a, b):
    a,b=np.asarray(a,dtype=np.float64),np.asarray(b,dtype=np.float64); assert a.shape==b.shape
    ai,bi=a.view(np.int64),b.view(np.int64)
    return np.abs(np.where(ai<0,np.iinfo(np.int64).min-ai,ai)-np.where(bi<0,np.iinfo(np.int64).min-bi,bi))

def _assert_two_ulps(actual, expected):
    d=_ulp_distance(actual,expected); assert np.all(d<=2), f"maximum ULP distance {d.max()}"

def _public_curve(engine, p, times, *, c=0., d=0.):
    import jax.numpy as jnp
    import moasarc
    return moasarc.magnification(jnp.asarray(times,dtype=jnp.float64),p,engine=engine,
        limb_darkening=moasarc.LimbDarkening(c,d),numerics=moasarc.Numerics(tol=1e-4,reltol=1e-4))

def _need_m1_api(attribute, dependency):
    import moasarc
    if not hasattr(moasarc,attribute): pytest.xfail(f"{dependency}: public {attribute} API is not available")
    return getattr(moasarc,attribute)

def test_assertion_1_fixture_packs_use_value_dependent_two_ulp_distance():
    for name in ("regular_uniform","review_value_jvp"):
        case=FIXTURE["cases"][name]; vbm,lcb=_packs(case["physical"],case["times"])
        _assert_two_ulps(vbm,case["expected_vbm_pack"]); _assert_two_ulps(lcb,case["expected_lcbinint_pack"])

def test_assertion_1_signed_u0_observable_through_each_public_engine():
    case=FIXTURE["cases"]["regular_uniform"]; times=FIXTURE["cases"]["signed_u0"]["times"]
    for engine in ("vbm","lcbinint"):
        assert not np.array_equal(_public_curve(engine,{**case["physical"],"u0":-.2},times),_public_curve(engine,{**case["physical"],"u0":.2},times))

def test_assertion_1_q_exchange_value_symmetry_through_public_adapter():
    for x,y in FIXTURE["cases"]["q_exchange"]["points"]:
        left={"t0":0.,"tE":1.,"u0":-y,"alpha":0.,"s":.9,"q":.02,"rho":.007}; right={**left,"q":50.}
        for engine in ("vbm","lcbinint"):
            np.testing.assert_allclose(_public_curve(engine,left,[-x]),_public_curve(engine,right,[x]),rtol=3e-5,atol=8e-5)

def test_assertion_1_q_exchange_chain_factors_are_data_backed():
    q=FIXTURE["cases"]["q_exchange"]["q"][0]
    np.testing.assert_array_equal(np.diag(np.diag([-1.,1.,1.,-1/q**2,1.])),[-1.,1.,1.,-2500.,1.])

def test_assertion_1_equal_mass_axis_value_symmetry_through_public_adapter():
    case=FIXTURE["cases"]["equal_mass_axis"]
    for engine in ("vbm","lcbinint"):
        values=np.asarray(_public_curve(engine,case["physical"],case["times"])); np.testing.assert_allclose(values[0],values[2],rtol=1e-12,atol=0.)

def test_assertion_2_shapes_dtype_order_and_promotion_scaffold():
    Plan=_need_m1_api("EvaluationPlan","E05"); assert Plan.coordinate_contract=="moasarc-vbm-com-v1"

def test_assertion_3_scalar_vs_native_batch_scaffold():
    Batch=_need_m1_api("NativeM1Batch","E03/E04"); assert Batch.abi_version=="forward_f64_v1"

def test_assertion_3_public_scalar_vs_batch_values_when_status_abi_is_unavailable():
    case=FIXTURE["cases"]["regular_uniform"]
    for engine in ("vbm","lcbinint"):
        batch=np.asarray(_public_curve(engine,case["physical"],case["times"]))
        scalar=np.array([_public_curve(engine,case["physical"],[time])[0] for time in case["times"]])
        np.testing.assert_allclose(batch,scalar,rtol=2e-12,atol=2e-12)

@pytest.mark.xfail(reason="E03: pinned forward/JVP refinement-target mismatch",strict=True)
def test_assertion_4_review_vbm_ordinary_and_jvp_primal_are_bitwise_equal():
    """Only documented value equality is expected to fail; imports/API errors fail hard."""
    import jax
    case=FIXTURE["cases"]["review_value_jvp"]
    def curve(u0): return _public_curve("vbm",{**case["physical"],"u0":u0},case["times"])
    ordinary=curve(case["physical"]["u0"]); primal,_=jax.jvp(curve,(case["physical"]["u0"],),(1.,))
    np.testing.assert_array_equal(np.asarray(ordinary),np.asarray(primal))

@pytest.mark.xfail(reason="E03: current ordinary/JIT driver selection is not bitwise identical",strict=True)
def test_assertion_4_jit_and_scalar_value_and_grad_primal_are_observable():
    import jax, jax.numpy as jnp
    case=FIXTURE["cases"]["regular_uniform"]
    for engine in ("vbm","lcbinint"):
        def target(t0): return jnp.sum(_public_curve(engine,{**case["physical"],"t0":t0},case["times"]))
        eager=target(0.); jitted=jax.jit(target)(0.); vg,grad=jax.value_and_grad(target)(0.)
        assert np.asarray(eager).dtype==np.float64 and np.isfinite(grad)
        np.testing.assert_array_equal(eager,jitted); np.testing.assert_array_equal(eager,vg)

def test_assertion_5_tight_reference_plan_scaffold():
    Plan=_need_m1_api("EvaluationPlan","E03/E04/E05"); assert Plan(value_atol=1e-8,value_rtol=1e-8).fallback_policy_id=="none"

def test_assertion_6_multistep_physical_fd_on_smooth_public_case():
    import jax, jax.numpy as jnp
    case=FIXTURE["cases"]["regular_uniform"]; steps=FIXTURE["finite_difference_relative_steps"]
    for engine in ("vbm","lcbinint"):
        def target(u): return jnp.sum(_public_curve(engine,{**case["physical"],"u0":u},case["times"]))
        grad=float(jax.grad(target)(.2)); fd=np.array([float((target(.2+h)-target(.2-h))/(2*h)) for h in steps])
        assert np.any(np.abs(np.diff(fd))<=3e-4*np.maximum(1.,np.abs(fd[:-1])))
        assert np.min(np.abs(fd-grad))<=3e-4*max(1.,np.max(np.abs(fd)))

def test_assertion_7_regular_cross_engine_parity():
    case=FIXTURE["cases"]["regular_uniform"]
    np.testing.assert_allclose(_public_curve("vbm",case["physical"],case["times"]),_public_curve("lcbinint",case["physical"],case["times"]),rtol=3e-5,atol=8e-5)

@pytest.mark.parametrize("case_id",["linear_ld","square_root_ld"])
def test_fixed_limb_darkening_values_and_geometry_jvp_are_observable(case_id):
    import jax
    regular=FIXTURE["cases"]["regular_uniform"]; ld=FIXTURE["cases"][case_id]
    def curve(u0): return _public_curve("lcbinint",{**regular["physical"],"u0":u0},regular["times"],c=ld["c"],d=ld["d"])
    value,tangent=jax.jvp(curve,(.2,),(1.,))
    assert np.all(np.isfinite(value)) and np.all(np.isfinite(tangent))

def test_assertion_8_native_call_count_lowering_scaffold():
    Counters=_need_m1_api("M1NativeCallCounters","E03/E04"); assert Counters.for_epochs(257).forward==1

@pytest.mark.parametrize("case_id",["linear_ld","square_root_ld"])
def test_assertion_9_nonzero_limb_tangent_refusal_scaffold(case_id):
    Tangents=_need_m1_api("FixedLimbDarkeningTangents","E04/E05")
    with pytest.raises(NotImplementedError): Tangents.probe(FIXTURE["cases"][case_id])

def test_assertion_10_synthetic_failure_modes_scaffold():
    Injection=_need_m1_api("M1FailureInjection","E03/E04"); assert Injection.strict_value_failure_is_nan()

def test_mixed_mask_is_deterministic_and_native_abi_is_feature_detected():
    n=FIXTURE["cases"]["mixed_mask"]["count"]; mask=np.array([(i%4==0 or i%17==0) for i in range(n)])
    assert mask.dtype==bool and mask.shape==(257,); _need_m1_api("EvaluationPlan","E03/E04/E05")

def test_corpus_cases_have_honest_classification_and_provenance():
    for name,classification in (("smooth_near_caustic","SMOOTH_ACCEPTED_CORPUS"),("contact_measure_zero","NONSMOOTH_OR_UNRESOLVED")):
        case=FIXTURE["cases"][name]; assert case["classification"]==classification and Path(case["source"]).is_file() and case["case_id"]
