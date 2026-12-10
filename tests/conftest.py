"""Shared test setup: optional engines and native batch ABI counters."""
import importlib.util

import jax
import pytest

# autodiff-vbm (with VBMicrolensing) is an optional engine that the base
# installation does not include.  Its tests run only where it is installed.
HAS_VBM = all(
    importlib.util.find_spec(name) is not None
    for name in ("autodiff_vbm", "VBMicrolensing")
)
_VBM_PARAMS = {"vbm", "autodiff_vbm"}


def _lcbinint_has_integration_abi():
    try:
        from lcbinint_jax import cpp_backend
    except ImportError:
        return False
    return hasattr(cpp_backend, "binary_algebraic_boundary_batch_value_jacobian_ffi")


# The pinned algebraic-boundary lcbinint (ABI lcbinint-algebraic-batch-v3)
# does not yet meet these contracts, which were recorded against the
# integration ABI.  They are strict xfails, so a build that meets them
# makes the suite fail until the entry is removed.
ALGEBRAIC_ABI_GAPS = {
    "test_m1_contract.py::test_each_nonzero_limb_tangent_is_refused_scaffold[sqrt-c]":
        "supports only uniform or linear limb darkening",
    "test_m1_contract.py::test_each_nonzero_limb_tangent_is_refused_scaffold[sqrt-d]":
        "supports only uniform or linear limb darkening",
    "test_m1_contract.py::test_mixed_mask_method_status_and_repeated_determinism_scaffold[lcbinint]":
        "does not report refinement levels",
}


def pytest_configure(config):
    config.addinivalue_line("markers", "vbm: needs the optional autodiff-vbm engine")


def pytest_collection_modifyitems(config, items):
    if not _lcbinint_has_integration_abi():
        for item in items:
            key = f"{item.path.name}::{item.name}"
            if key in ALGEBRAIC_ABI_GAPS:
                item.add_marker(pytest.mark.xfail(
                    strict=True,
                    reason="algebraic-boundary lcbinint " + ALGEBRAIC_ABI_GAPS[key],
                ))
    if HAS_VBM:
        return
    skip = pytest.mark.skip(reason="the optional autodiff-vbm engine is not installed")
    for item in items:
        params = getattr(getattr(item, "callspec", None), "params", {})
        uses_vbm = any(
            isinstance(value, str) and value in _VBM_PARAMS for value in params.values()
        )
        if uses_vbm or item.get_closest_marker("vbm"):
            item.add_marker(skip)


@pytest.fixture
def native_counter(monkeypatch):
    return lambda engine: _native_counter(engine, monkeypatch)


def _native_counter(engine, monkeypatch):
    if engine == "vbm":
        from autodiff_vbm._kernel import native_contract_call_counters

        native_contract_call_counters(reset=True)
        return native_contract_call_counters

    from lcbinint_jax import cpp_backend
    if hasattr(cpp_backend, "algebraic_boundary_batch_call_counters"):
        cpp_backend.reset_algebraic_boundary_batch_call_counters()
        return cpp_backend.algebraic_boundary_batch_call_counters

    # The experiment ABI has no runtime counters. Record each actual FFI
    # output when the compiled executable runs, including cached calls.
    counts = {"forward": 0, "jacobian": 0}
    original = cpp_backend._algebraic_boundary_batch_call

    def record(*args, include_jacobian):
        result = original(*args, include_jacobian=include_jacobian)
        key = "jacobian" if include_jacobian else "forward"

        def increment(_):
            counts[key] += 1

        jax.debug.callback(increment, result[0][0], ordered=True)
        return result

    monkeypatch.setattr(cpp_backend, "_algebraic_boundary_batch_call", record)
    return counts.copy
