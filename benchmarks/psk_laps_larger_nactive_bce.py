"""P5-2: single-seed check of B/C/E at 3x n_active/n_effective.

The 3-seed comparison in ``psk_laps_multiseed_bce.py`` at n_active=16 found
no statistically defensible efficiency ranking between B, C, and E (their
ESS/wall-time medians were all within noise of each other, 0.00394-0.00414).
That result's own writeup flagged a larger n_active/n_effective run as the
needed next check. This script reuses psk_laps_five_way_benchmark.py's
exact reference-construction functions and _run_method unchanged, only
scaling n_active 16 -> 48 and n_effective 32 -> 96 (n_total/n_steps/
n_max_steps held fixed, since n_total also drives run_laps_smc's per-
particle post-processing loop cost and n_steps/n_max_steps are independent
of ensemble size). Single seed only (this scale is already substantially
more expensive than the n_active=16 runs) -- a sanity check on direction,
not a replacement for the multi-seed comparison at this larger scale.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tests"))

from psk_laps_five_way_benchmark import (  # noqa: E402
    _method_b_reference,
    _method_c_reference,
    _method_e_reference,
    _production_model,
    _roman_context,
    _roman_fixture,
    _run_method,
    _RUN_SETTINGS,
)
from test_roman_fast_optimizer_integration import _model as _state_vector_model  # noqa: E402

_LARGER_SETTINGS = dict(_RUN_SETTINGS)
_LARGER_SETTINGS.update(n_active=48, n_effective=96)

_SEED = 371


def main():
    event, truth = _roman_fixture()
    context = _roman_context()

    methods = (
        ("B_legacy_global_student_t",
         lambda: _state_vector_model(event, truth), _method_b_reference),
        ("C_h3_fixed_anchor",
         lambda: _state_vector_model(event, truth), _method_c_reference),
        ("E_psk_laps",
         lambda: _production_model(event, truth, context), _method_e_reference),
    )

    reports = []
    for name, build_model, build_reference in methods:
        model = build_model()
        reference = build_reference(truth)
        try:
            # _run_method hardcodes _RUN_SETTINGS internally; patch module
            # state for the duration of this call instead of duplicating
            # its body, so this stays a thin re-use rather than a fork.
            import psk_laps_five_way_benchmark as _mod
            original_settings = _mod._RUN_SETTINGS
            _mod._RUN_SETTINGS = _LARGER_SETTINGS
            try:
                report = _run_method(name, model, reference, seed=_SEED)
            finally:
                _mod._RUN_SETTINGS = original_settings
        except Exception as exc:  # noqa: BLE001
            report = {"method": name, "error": f"{type(exc).__name__}: {exc}"}
        reports.append(report)
        print(json.dumps(report, indent=2, default=float))

    return reports


if __name__ == "__main__":
    main()
