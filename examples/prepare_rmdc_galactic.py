"""Prepare the RMDC 321529 inputs for the Galactic notebook."""
import argparse
import json
from pathlib import Path
import shutil

import numpy as np


def write_photometry(out):
    data_dir = Path(__file__).resolve().parent / "data"
    with np.load(data_dir / "rmdc26_321529.npz") as data:
        peak = (data["time"] > 12908) & (data["time"] < 12980)
        jd = data["time"][peak] + 2450000
        np.savetxt(out / "F146.txt", np.column_stack([jd, data["flux"][peak], data["flux_err"][peak]]))
        np.savetxt(out / "F087.txt", np.column_stack([data["time_f087"] + 2450000,
                                                       data["flux_f087"], data["flux_err_f087"]]))
        np.savetxt(out / "satellite.txt", data["ephemeris_peak"])
    shutil.copyfile(data_dir / "rmdc26_321529_calibration.json", out / "event.json")


if __name__ == "__main__":
    from gapmoe.pre_runner import PreRunner
    from gapmoe.priors.high_level import IsochroneModel
    from gapmoe.source_selection import GenulensSourceModel
    from moasarc.source_star import ROMAN_ISOCHRONE_TABLE

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("genulens_root", type=Path, help="built genulens checkout with pre_gapmoe programs")
    parser.add_argument("--output", type=Path, default=Path("roman-inputs"))
    args = parser.parse_args()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    write_photometry(out)
    cfg = json.loads((out / "event.json").read_text())
    PreRunner(genulens_root=args.genulens_root.resolve(), output_dir=out, backend="cli").run(
        ra_deg=cfg["ra_deg"], dec_deg=cfg["dec_deg"], run_name="tables",
        rho_step_pc=10, murel_distance_step_pc=1000, n_simu=100000, seed=321529)
    iso = IsochroneModel("F146mag", ("F087mag", "F146mag"))
    sources = GenulensSourceModel(isochrone_table_path=str(ROMAN_ISOCHRONE_TABLE))
    iso.build(reference_edges=np.arange(-8,18.01,.1), color_edges=np.arange(-1.5,6.01,.05),
              source_model=sources).table.save_npz(out / "cmd.npz")
