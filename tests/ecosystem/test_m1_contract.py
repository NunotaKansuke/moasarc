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

@pytest.mark.parametrize("engine",["autodiff_vbm","lcbinint"])
def test_assertion_1_q_exchange_real_low_level_jacobian(engine):
    """Evaluate both real engines at reciprocal/reflected smooth geometry."""
    import jax, jax.numpy as jnp
    z=jnp.array([.037,-.021,.007,.02,.9],dtype=jnp.float64) # x,y,rho,q,s
    if engine=="autodiff_vbm":
        from autodiff_vbm import binary_mag_from_trajectory
        def value(p): return binary_mag_from_trajectory(jnp.array([p[0]]),jnp.array([p[1]]),p[2],p[3],jnp.array([p[4]]),tol=1e-4,retol=1e-4)[0]
        tolerance=2e-8
    else:
        import lcbinint
        curve=lcbinint.LightCurve(lens="binary",options=lcbinint.Options(jax=True,coordinates="vbm",tol=1e-4,reltol=1e-4))
        # At time 0, t0=x and u0=-y expose the native VBM source coordinates.
        def value(p): return curve.magnification(jnp.array([0.]),dict(t0=p[0],tE=1.,u0=-p[1],alpha=0.,s=p[4],q=p[3],rho=p[2]))[0]
        tolerance=3e-4
    reflected=z.at[0].set(-z[0]).at[3].set(1/z[3])
    a,b=value(z),value(reflected); ja,jb=jax.jacrev(value)(z),jax.jacrev(value)(reflected)
    np.testing.assert_allclose(a,b,rtol=tolerance,atol=tolerance)
    np.testing.assert_allclose(ja[0],-jb[0],rtol=tolerance,atol=tolerance)
    np.testing.assert_allclose(ja[1:3],jb[1:3],rtol=tolerance,atol=tolerance)
    np.testing.assert_allclose(ja[4],jb[4],rtol=tolerance,atol=tolerance)
    np.testing.assert_allclose(ja[3],-jb[3]/z[3]**2,rtol=tolerance,atol=tolerance)

def test_assertion_1_equal_mass_axis_value_symmetry_through_public_adapter():
    case=FIXTURE["cases"]["equal_mass_axis"]
    for engine in ("vbm","lcbinint"):
        values=np.asarray(_public_curve(engine,case["physical"],case["times"])); np.testing.assert_allclose(values[0],values[2],rtol=1e-12,atol=0.)

def test_assertion_2_shapes_dtype_order_and_promotion_scaffold():
    Plan=_need_m1_api("EvaluationPlan","E05") # EvaluationPlan(**fixture_plan), immutable/serialisable
    plan=Plan(**FIXTURE["plan"]); result=plan.validate_inputs(np.ones(5,dtype=np.float32),np.ones(5,dtype=bool))
    assert result.times.shape==(5,) and result.times.dtype==np.float64 and result.finite_mask.dtype==bool
    for bad in (np.ones((1,5)),np.ones(5,dtype=np.complex128)):
        with pytest.raises((TypeError,ValueError)): plan.validate_inputs(bad,np.ones(5,dtype=bool))

def test_assertion_3_scalar_vs_native_batch_scaffold():
    Batch=_need_m1_api("NativeM1Batch","E03/E04") # forward_f64_v1/value_jacobian_f64_v1(inputs)
    case=FIXTURE["cases"]["regular_uniform"]; out=Batch.value_jacobian_f64_v1(case["physical"],np.asarray(case["times"]),FIXTURE["plan"])
    scalar=[Batch.value_jacobian_f64_v1(case["physical"],np.array([t]),FIXTURE["plan"]) for t in case["times"]]
    assert out.A.shape==(5,) and out.J_geom.shape==(5,5) and out.A.dtype==np.float64
    np.testing.assert_allclose(out.A,[row.A[0] for row in scalar],rtol=2e-12,atol=2e-12)
    assert np.array_equal(out.status,[row.status[0] for row in scalar]) and np.array_equal(out.method,[row.method[0] for row in scalar])

def test_assertion_3_public_scalar_vs_batch_values_when_status_abi_is_unavailable():
    case=FIXTURE["cases"]["regular_uniform"]
    for engine in ("vbm","lcbinint"):
        batch=np.asarray(_public_curve(engine,case["physical"],case["times"]))
        scalar=np.array([_public_curve(engine,case["physical"],[time])[0] for time in case["times"]])
        np.testing.assert_allclose(batch,scalar,rtol=2e-12,atol=2e-12)

@pytest.mark.xfail(reason="E03: pinned forward/JVP refinement-target mismatch",raises=AssertionError,strict=True)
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
    compile_curve=_need_m1_api("compile_m1_curve","E03/E04/E05")
    case=FIXTURE["cases"]["regular_uniform"]; loose=compile_curve("vbm",case["physical"],case["times"],FIXTURE["plan"])
    tight=compile_curve("vbm",case["physical"],case["times"],{**FIXTURE["plan"],"value_atol":1e-8,"value_rtol":1e-8,"fallback_policy_id":"none"})
    value,reference=loose.value(),tight.value(); budget=1e-4+1e-4*np.maximum(1,np.abs(reference))
    assert np.all(np.abs(value-reference)<=budget)

def test_assertion_6_multistep_physical_fd_on_smooth_public_case():
    # Expected E05 signature: compile_m1_curve(engine, physical, times, plan)
    # -> object.value_jacobian()=(A,J_phys,diagnostics), object.value().
    compile_curve=_need_m1_api("compile_m1_curve","E03/E04/E05")
    case=FIXTURE["cases"]["regular_uniform"]; steps=FIXTURE["finite_difference_relative_steps"]
    plan={**FIXTURE["plan"],"value_atol":1e-8,"value_rtol":1e-8,"fallback_policy_id":"none"}
    for engine in ("vbm","lcbinint"):
        curve=compile_curve(engine,case["physical"],case["times"],plan)
        _,jac,_=curve.value_jacobian()
        for column,name in enumerate(FIXTURE["physical_order"]):
            values=[]
            for h in steps:
                plus,minus=dict(case["physical"]),dict(case["physical"])
                if name in {"tE","s","q","rho"}: plus[name]*=np.exp(h); minus[name]*=np.exp(-h); denominator=2*h
                else: plus[name]+=h; minus[name]-=h; denominator=2*h
                values.append((compile_curve(engine,plus,case["times"],plan).value()-compile_curve(engine,minus,case["times"],plan).value())/denominator)
            values=np.asarray(values); assert np.any(np.abs(np.diff(values,axis=0))<=3e-4*np.maximum(1.,np.abs(values[:-1])))
            np.testing.assert_allclose(jac[:,column],values[np.argmin(np.max(np.abs(values-jac[:,column]),axis=1))],rtol=3e-4,atol=3e-4)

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
    compile_curve=_need_m1_api("compile_m1_curve","E03/E04/E05")
    for n in (1,5,257):
        curve=compile_curve("vbm",FIXTURE["cases"]["regular_uniform"]["physical"],np.linspace(-.1,.1,n),FIXTURE["plan"])
        assert curve.lowered_native_call_counts("ordinary")=={"forward":1,"jacobian":0}
        assert curve.lowered_native_call_counts("jvp")=={"forward":0,"jacobian":1}

@pytest.mark.parametrize("case_id",["linear_ld","square_root_ld"])
def test_assertion_9_nonzero_limb_tangent_refusal_scaffold(case_id):
    compile_curve=_need_m1_api("compile_m1_curve","E04/E05")
    with pytest.raises(NotImplementedError): compile_curve("lcbinint",FIXTURE["cases"]["regular_uniform"]["physical"],FIXTURE["cases"]["regular_uniform"]["times"],{**FIXTURE["plan"],"fixed_limb_darkening":FIXTURE["cases"][case_id]},tangent_ld=(1.,0.))

def test_assertion_10_synthetic_failure_modes_scaffold():
    Injection=_need_m1_api("M1FailureInjection","E03/E04")
    strict=Injection.evaluate(kind="gradient",strict=True); loose=Injection.evaluate(kind="gradient",strict=False); value=Injection.evaluate(kind="value",strict=False)
    assert strict.status!="OK" and np.isnan(strict.jacobian).all() and loose.status!="OK" and np.isfinite(loose.gradient_error).all()
    assert value.status!="OK" and np.isnan(value.value).all() and np.isnan(value.jacobian).all()

def test_mixed_mask_is_deterministic_and_native_abi_is_feature_detected():
    n=FIXTURE["cases"]["mixed_mask"]["count"]; mask=np.array([(i%4==0 or i%17==0) for i in range(n)])
    assert mask.dtype==bool and mask.shape==(257,); _need_m1_api("EvaluationPlan","E03/E04/E05")

def test_lcbinint_corpus_smooth_case_is_evaluated_and_classified():
    case=FIXTURE["cases"]["lcbinint_smooth_near_caustic"]
    assert Path(case["source"]).is_file() and case["classification"]=="SMOOTH_ACCEPTED_CORPUS"
    assert np.all(np.isfinite(_public_curve("lcbinint",case["physical"],case["times"])))

@pytest.mark.parametrize("name",["autodiff_vbm_smooth_near_caustic","contact_measure_zero"])
def test_missing_corpus_source_is_explicit_dependency(name):
    case=FIXTURE["cases"][name]
    if case["classification"]=="MISSING_SOURCE_DEPENDENCY": pytest.xfail(f"{case['owner']}: {case['reason']}")
    raise AssertionError("replace missing-source fixture only with provenance-backed input")
