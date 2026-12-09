"""Prepare the RMDC 321529 inputs for the Galactic notebook."""
import argparse
import json
from pathlib import Path

import numpy as np


if __name__ == "__main__":
    from gapmoe.pre_runner import PreRunner
    from gapmoe.priors.high_level import IsochroneModel
    from gapmoe.source_selection import GenulensSourceModel
    from moasarc.source_star import ROMAN_ISOCHRONE_TABLE

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("genulens_root", nargs="?", type=Path, help="use pre_gapmoe executables from this checkout instead of the installed Python bindings")
    parser.add_argument("--output", type=Path, default=Path("roman-inputs"))
    args = parser.parse_args()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    calibration = Path(__file__).with_name("data") / "rmdc26_321529_calibration.json"
    cfg = json.loads(calibration.read_text())
    PreRunner(genulens_root=args.genulens_root, output_dir=out).run(
        ra_deg=cfg["ra_deg"], dec_deg=cfg["dec_deg"], run_name="tables",
        rho_step_pc=10, murel_distance_step_pc=1000, n_simu=100000, seed=321529)
    iso = IsochroneModel("F146mag", ("F087mag", "F146mag"))
    sources = GenulensSourceModel(isochrone_table_path=str(ROMAN_ISOCHRONE_TABLE))
    iso.build(reference_edges=np.arange(-8,18.01,.1), color_edges=np.arange(-1.5,6.01,.05),
              source_model=sources).table.save_npz(out / "cmd.npz")
