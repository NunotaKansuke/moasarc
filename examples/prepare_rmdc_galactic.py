"""Prepare the RMDC 321529 inputs for the Galactic notebook."""
import argparse
import json
from pathlib import Path

import numpy as np


def main():
    from astropy.coordinates import SkyCoord
    from gapmoe import Histogram
    from gapmoe.pre_runner import PreRunner
    from gapmoe.priors.high_level import IsochroneModel
    from gapmoe.source_selection import GenulensSourceModel

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("genulens_root", nargs="?", type=Path, help="use pre_gapmoe executables from this checkout instead of the installed Python bindings")
    parser.add_argument("--output", type=Path, default=Path("roman-inputs"))
    args = parser.parse_args()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    calibration = Path(__file__).with_name("data") / "rmdc26_321529_calibration.json"
    cfg = json.loads(calibration.read_text())
    bands = ("F087mag", "F146mag")
    if args.genulens_root is None:
        sky = SkyCoord(cfg["ra_deg"], cfg["dec_deg"], unit="deg").galactic
        Histogram.prepare(out / "tables", l=sky.l.deg, b=sky.b.deg,
                          source_bands=bands, rho_step_pc=10,
                          murel_distance_step_pc=1000, n_simu=100000, seed=321529)
        return

    iso = IsochroneModel(bands[1], bands)
    table = iso.build(
        reference_edges=np.arange(-8, 18.01, .1), color_edges=np.arange(-1.5, 6.01, .05),
        source_model=GenulensSourceModel(bands=bands),
    ).table
    result = PreRunner(genulens_root=args.genulens_root, output_dir=out).run(
        ra_deg=cfg["ra_deg"], dec_deg=cfg["dec_deg"], run_name="tables", cmd_prior=table,
        rho_step_pc=10, murel_distance_step_pc=1000, n_simu=100000, seed=321529,
        murel_options={"JOINTMOTION": 1})
    with result.murel_path.open() as stream:
        for line in stream:
            if line.strip() == "# gapmoe_schema: joint_motion_v1":
                return
            if not line.startswith("#"):
                break
    raise RuntimeError("The specified genulens checkout did not generate joint_motion_v1.")


if __name__ == "__main__":
    main()
