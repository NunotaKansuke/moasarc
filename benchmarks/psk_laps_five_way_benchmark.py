"""P5-1/P5-2: five-way LAPS-SMC comparison on the Roman fast fixture.

``.note/PSK-LAPS_implementation_plan.md`` section P5 calls for 5 comparison
methods -- A standard pocoMC (scientific prior directly), B legacy LAPS
global Student-t, C H3 fixed-anchor (frozen baseline), D standard Kepler
elements direct, E PSK-LAPS -- run on a common event with a common metrics
set (ESS/N_like, ESS/wall, first_lambda, invalid_fraction, evidence
variance, reference-construction cost).

This first pass wires methods **A** and **E only**: both use PSK
coordinates and reuse ``tests/test_laps_psk_production_run.py``'s exact,
already-validated production model/fixture/reference-construction (P4-3),
differing only in the reference handed to ``run_laps_smc``:

- A: :class:`~moasarc.laps.reference.IndependentPriorReference` over the 9
  non-orbital coordinates plus the 5 PSK box coordinates (log_s, h, k,
  cos_i, mean_longitude) -- i.e. exactly the model's own registered
  per-coordinate priors, replayed with *no* LAPS fitting/anchoring at all
  (the textbook "hand pocoMC the raw prior" baseline).
- E: the P4-2/P4-3 ``StructuredReference`` (fixed-anchor Student-t over the
  10 light-curve/scale coordinates x :class:`~moasarc.laps.kepler_prior.KeplerPriorBlock`
  over the 4 orbital DOF).

Methods B (a single *global*, non-block Student-t reference -- the
pre-H3 LAPS baseline), C (H3's ``orbit_block`` fixed-anchor conditional +
state-vector Kepler elements), and D (state-vector Kepler elements sampled
directly from their own scientific prior, no LAPS reference) are not yet
wired: C and D need a state-vector-coordinate production model (this
benchmark's methods so far only exercise the PSK coordinate path), which is
a separate, currently-unwritten piece of infrastructure (H3's existing
tests build such a model for *synthetic* light curves, not yet for this
real Roman fixture). Wiring B/C/D is left for the next P5-1 increment
(tracked in the P5 checklist item, not silently glossed over here).

Run directly (not via pytest): needs a real ``lcbinint``, ``pocomc``, and
``gapmoe.orbit.projected_kepler`` on ``PYTHONPATH``.
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tests"))

import moasarc  # noqa: E402
from moasarc.laps.diagnostics import classify_failure, run_diagnostics  # noqa: E402
from moasarc.laps.kepler_prior import KeplerPriorBlock  # noqa: E402
from moasarc.laps.pocomc_adapter import run_laps_smc  # noqa: E402
from moasarc.laps.reference import IndependentPriorReference, StudentTMixture  # noqa: E402
from moasarc.laps.structured import (  # noqa: E402
    BlockLayout,
    FixedAnchorConditional,
    StructuredReference,
)
from _pocomc_seed import seed_everything  # noqa: E402
from test_laps_psk_production_run import (  # noqa: E402
    _production_model,
    _production_q0,
    _roman_context,
    _roman_fixture,
    _truth_vector,
)

_E_MAX = 0.95

# Same scale test_laps_psk_production_run.py calibrated to a completing,
# seed-stable run (~4-5 min total for 2 seeds with the real engine); reused
# here unchanged so results are comparable to that file's own numbers.
_RUN_SETTINGS = dict(
    n_total=64, n_evidence=0, progress=False,
    n_effective=32, n_active=16, n_steps=1, n_max_steps=2,
    precondition=False,
)


def _method_a_reference(truth):
    priors = {
        "t0": moasarc.Uniform(truth["t0"] - 0.3, truth["t0"] + 0.3),
        "u0": moasarc.Uniform(0.018, 0.045),
        "tE": moasarc.Uniform(26.0, 35.0),
        "alpha": moasarc.Uniform(0.08, 0.20),
        "rho": moasarc.LogUniform(0.0012, 0.0025),
        "s": moasarc.LogUniform(1.12, 1.32),
        "q": moasarc.LogUniform(0.0006, 0.0016),
        "piEN": moasarc.Uniform(0.02, 0.22),
        "piEE": moasarc.Uniform(-0.18, 0.04),
        "log_s": moasarc.Uniform(-3.0, 3.0),
        "cos_i": moasarc.Uniform(-1.0, 1.0),
        "mean_longitude": moasarc.Uniform(-math.pi, math.pi),
    }
    non_hk = IndependentPriorReference(priors)
    # h, k get the true joint scientific prior on this production model:
    # add_psk_orbit_block's own default Uniform(-1,1)^2 box (this production
    # configuration does not register add_psk_orbital_prior's disk
    # correction -- expose_hk is incompatible with the real lcbinint engine,
    # see test_laps_psk_production_run.py's module docstring -- so the
    # box, not KeplerPriorBlock's disk, is this model's actual (h, k) prior).
    hk = FixedAnchorConditional(
        IndependentPriorReference(
            {"h": moasarc.Uniform(-1.0, 1.0), "k": moasarc.Uniform(-1.0, 1.0)}
        )
    )
    layout = BlockLayout(
        y_indices=list(range(9)) + [9, 12, 13], z_indices=[10, 11],
    )
    return StructuredReference(layout, non_hk, hk)


def _method_e_reference(truth):
    return _production_q0(truth)


def _run_method(name, model, reference, context, *, seed):
    t0 = time.time()
    seed_everything(seed)
    result = run_laps_smc(model, reference, random_state=seed, **_RUN_SETTINGS)
    wall = time.time() - t0

    diagnostics = run_diagnostics(model, reference, result, context=context)
    labels = classify_failure(diagnostics, n=_RUN_SETTINGS["n_total"])
    orbital = diagnostics["projected_kepler"]

    n_like = int(result["sampler"].particles.compute_results()["calls"][-1])
    ess = orbital["block_loo_ess"]
    logz, logz_err = result["sampler"].evidence()

    return {
        "method": name,
        "wall_seconds": wall,
        "n_like": n_like,
        "ess_over_n_like": (
            float(np.mean(list(ess.values())) / n_like) if ess else None
        ),
        "first_lambda": orbital["first_lambda"],
        "rejuvenation_acceptance": orbital["rejuvenation_acceptance"],
        "invalid_fraction": orbital["invalid_fraction"],
        "logz": logz,
        "logz_err": logz_err,
        "failure_labels": labels,
    }


def main():
    event, truth = _roman_fixture()
    context = _roman_context()

    reports = []
    for name, build_reference, seed in (
        ("A_standard_pocomc_psk", _method_a_reference, 61),
        ("E_psk_laps", _method_e_reference, 62),
    ):
        model = _production_model(event, truth, context)
        reference = build_reference(truth)
        report = _run_method(name, model, reference, context, seed=seed)
        reports.append(report)
        print(json.dumps(report, indent=2, default=float))

    return reports


if __name__ == "__main__":
    main()
