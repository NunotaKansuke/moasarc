"""Counter access for the supported native batch ABIs."""
import jax
import pytest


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
