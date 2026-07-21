"""P5-2: multi-seed run-to-run variance for methods B, C, E on the Roman fixture.

``psk_laps_five_way_benchmark.py``'s single-seed pass (twice, once with an
unrealistically privileged Method C configuration and once with a more
realistic one) both found B (legacy global Student-t) and C (H3
fixed-anchor) edging out E (PSK-LAPS) on wall time and likelihood calls,
with A and D (no-fitting baselines) unambiguously worse on every metric in
both passes. The single-seed result doesn't distinguish "B/C are genuinely
more efficient here" from "n_active=16 noise happened to favor B/C this
particular draw" -- design doc section P5's own metrics list calls for
run-to-run variance for exactly this reason.

This script re-runs only B, C, E (A and D are not run again here: their
gap over B/C/E was large and consistent across both single-seed passes,
so re-confirming their inferiority with more seeds is low priority relative
to resolving the B/C-vs-E question) across several seeds, reusing
psk_laps_five_way_benchmark.py's exact reference-construction functions and
_run_method (same production model, same pocoMC settings) unchanged, and
reports the per-metric mean/std across seeds for each method.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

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
)
from test_roman_fast_optimizer_integration import _model as _state_vector_model  # noqa: E402

_SEEDS = (71, 172, 273)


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

    all_reports = {}
    for name, build_model, build_reference in methods:
        per_seed = []
        for seed in _SEEDS:
            model = build_model()
            reference = build_reference(truth)
            try:
                report = _run_method(name, model, reference, seed=seed)
            except Exception as exc:  # noqa: BLE001 -- one bad seed must not
                # stop the remaining seeds/methods from running.
                report = {"method": name, "seed": seed, "error": f"{type(exc).__name__}: {exc}"}
            else:
                report["seed"] = seed
            per_seed.append(report)
            print(json.dumps(report, indent=2, default=float))
        all_reports[name] = per_seed

    print("\n=== summary (mean +/- std across seeds) ===")
    numeric_keys = (
        "wall_seconds", "n_like", "ess_over_n_like", "block_ess_over_n_like",
        "first_lambda", "rejuvenation_acceptance", "invalid_fraction", "logz",
    )
    summary = {}
    for name, per_seed in all_reports.items():
        ok = [r for r in per_seed if "error" not in r]
        summary[name] = {"n_ok": len(ok), "n_seeds": len(per_seed)}
        for key in numeric_keys:
            values = [r[key] for r in ok if r.get(key) is not None]
            if values:
                summary[name][key] = {
                    "mean": float(np.mean(values)), "std": float(np.std(values)),
                }
    print(json.dumps(summary, indent=2, default=float))
    return all_reports, summary


if __name__ == "__main__":
    main()
