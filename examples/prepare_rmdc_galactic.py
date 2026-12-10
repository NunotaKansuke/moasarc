"""Prepare the RMDC 321529 inputs for the Galactic notebook."""
import argparse
import json
from pathlib import Path


def main():
    from astropy.coordinates import SkyCoord
    from gapmoe import Histogram

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("roman-inputs"))
    args = parser.parse_args()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    calibration = Path(__file__).with_name("data") / "rmdc26_321529_calibration.json"
    cfg = json.loads(calibration.read_text())
    sky = SkyCoord(cfg["ra_deg"], cfg["dec_deg"], unit="deg").galactic
    Histogram.prepare(out / "tables", l=sky.l.deg, b=sky.b.deg,
                      source_bands=("F087mag", "F146mag"), rho_step_pc=10,
                      murel_distance_step_pc=1000, n_simu=100000, seed=321529)


if __name__ == "__main__":
    main()
