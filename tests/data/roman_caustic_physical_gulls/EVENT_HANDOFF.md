# Roman physical caustic event — handoff

Use this directory for the new physically natural Roman regression event:
`/rogue1_8/nunota/moasarc/tests/data/roman_caustic_physical_gulls/`.

The authoritative photometry is
`roman_caustic_physical/roman_caustic_physical_0_0_9008.det.lc`; its 9,145
points are the original GULLS Roman cadence, blending and seeded noise, with
the signal replaced by the canonical VBM finite-source Kepler calculation.
Use `physical_truth.json` for all parameters rather than copying this note.

The source is real GULLS catalogue star 1225, with `DS=8.1488 kpc`,
`R=1.58693 Rsun`, and a solar-like atmosphere.  The physical lens is a
`0.5 Msun` binary at `DL=6.472073741 kpc`; `mu_rel=5 mas/yr` gives
`thetaE=0.35978005 mas` and `tE=26.28193 d`.  The planet has `q=1e-3`
(`166.31 Mearth`).  Its close-planet planetary-caustic trajectory has
`s=0.92`, `u0=0.032`, and `alpha=0 deg`, with a valid explicit Kepler state.

VBM coordinates are `JD-2450000`: `t0=11662.0`.  The parameter order is
`log_s, log_q, u0, alpha, log_rho, log_tE, t0, piEN, piEE, w1, w2, w3,
sz_over_s, a_over_r`.  The parallax vector is physically normalized:
`(piEN,piEE)=(0.0735254262,-0.0490169508)`, whose norm equals the closed
`piE=0.0883665648`.

Band/observatory order is F146/F087/F213; use conventional linear limb
coefficients `0.358/0.486/0.273`.  `truth_validation.json` records the final
full-data fixed-truth check: moasarc VBM yields `chi2/dof=1.0069997` with
per-band profiled source/blend fluxes.  The F146 planetary-caustic feature is
shown separately in `roman_caustic_physical_planetary_caustic_zoom.png`.
