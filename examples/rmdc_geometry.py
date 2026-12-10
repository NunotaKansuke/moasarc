"""Convert the RMDC binary-lens injection to the fitted Earth frame."""

import json
from pathlib import Path

import numpy as np

import moasarc as m
from gapmoe.EarthMotion import calc_vEarth


def earth_frame_injection(catalog, site, sky, t_ref):
    """Return the negative-u0 branch in BJD − 2450000, days and radians."""
    t_primary = float(catalog["t0lens1"]) - 2450000
    pi_e = float(catalog["piE"])
    pi_rel = 1 / catalog["Lens_Dist"] - 1 / catalog["Source_Dist"]  # mas, kpc
    mu_hel = np.array([catalog["murel_helio_delta"], catalog["murel_helio_alpha"]])
    mu_earth = mu_hel - pi_rel * np.asarray(calc_vEarth(t_ref, *sky))
    speed = np.linalg.norm(mu_earth)  # mas/year
    t_e = 365.25 * catalog["thetaE"] / speed
    pi_n, pi_east = pi_e * mu_earth / speed

    # Recover the Roman tangent velocity at primary closest approach. Only tE
    # and the direction of parallax enter the subsequent origin translation.
    roman = m.rebase_parallax_reference(
        t_ref, t_e, 0., 0., pi_n, pi_east, t_ref, t_primary, *sky, to_observer=site,
    )
    # RMDC gives the trajectory angle in degrees. This branch uses the
    # moasarc binary axis and a signed impact parameter.
    alpha = np.deg2rad(catalog["alpha"]) - np.pi
    shift = catalog["Planet_s"] * catalog["Planet_q"] / (1 + catalog["Planet_q"])
    t_center = t_primary - roman.tE * shift * np.cos(alpha)
    u_center = catalog["u0lens1"] - shift * np.sin(alpha)
    earth = m.rebase_parallax_reference(
        t_center, roman.tE, u_center, alpha, roman.piEN, roman.piEE,
        t_primary, t_ref, *sky, from_observer=site,
    )
    return {name: float(getattr(earth, name))
            for name in ("t0", "u0", "tE", "alpha", "piEN", "piEE")}


def main():
    """Print the prepared injection markers for the bundled 321529 example."""
    data = Path(__file__).with_name("data")
    cfg = json.loads((data / "rmdc26_321529_calibration.json").read_text())
    with np.load(data / "rmdc26_321529.npz") as catalog:
        site = m.Site("space", catalog["ephemeris"])
        injected = {k: float(catalog[col]) for k, col in
                    dict(s="Planet_s", q="Planet_q", rho="rho",
                         DL="Lens_Dist", DS="Source_Dist").items()}
        injected["piE"] = float(catalog["piE"])
        injected.update(earth_frame_injection(catalog, site, (cfg["ra_deg"], cfg["dec_deg"]), cfg["t_ref"]))
        injected["ML"] = float(catalog["Lens_Mass"] + catalog["Planet_mass"])
    injected["theta_uas"] = (1000 * injected["rho"] *
        (1/injected["DL"] - 1/injected["DS"]) / injected["piE"])
    print(json.dumps(injected, indent=2))


if __name__ == "__main__":
    main()
