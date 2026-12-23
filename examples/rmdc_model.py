"""Check the static RMDC 334943 model from the bundled F146 photometry."""

from pathlib import Path

import moasarc as m
import numpy as np

with np.load(Path(__file__).parent / "data" / "rmdc26_334943.npz") as data:
    curve = m.LightCurveData(data["time"], data["flux"], data["flux_err"], name="F146")
event = m.Event("334943").add(curve)
candidate = {
    "t0": 11821.26033249,
    "tE": 6.379136,
    "u0": -0.19491768,
    "alpha": -1.23161847,
    "s": 1.12719401,
    "q": 0.00891652,
    "rho": 0.00713694,
}
priors = {
    "t0": m.Uniform(curve.time.min(), curve.time.max()),
    "tE": m.LogUniform(0.3, 250),
    "u0": m.Uniform(-1, 1),
    "alpha": m.Uniform(-np.pi, np.pi),
    "s": m.Uniform(0.5, 2),
    "q": m.LogUniform(1e-4, 0.1),
    "rho": m.LogUniform(1e-4, 0.1),
}
model = m.Model(m.System(), m.Photometry(event), priors=priors)


if __name__ == "__main__":
    print(model.summary())
    report = model.check(candidate)
    print(report)
    report.require()
