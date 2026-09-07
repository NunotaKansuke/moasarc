"""Small public-API connection example; does not launch HMC.

Run on CPU with the installed native dependencies. Synthetic flux/prior
numbers illustrate wiring only and are not defaults for a physical event.
"""
import jax
import numpy as np
import moasarc

jax.config.update("jax_enable_x64", True)

PHYSICAL = dict(t0=0., tE=1., u0=.2, alpha=.3, s=1.2, q=.1, rho=.01)


def build_model():
    times = np.array([-.02, 0., .02])
    datasets = [
        moasarc.LightCurveData(times, np.full(3, 4.), np.full(3, .1), name="I"),
        moasarc.LightCurveData(times, np.full(3, 4.), np.full(3, .1), name="R",
                              limb_darkening=moasarc.LimbDarkening.linear(.4)),
    ]
    model = moasarc.BayesModel(data=datasets, engine="auto",
                              numerics=moasarc.Numerics(execution="batch"))
    model.prior("t0", moasarc.Normal(0., .02))
    for name, value in PHYSICAL.items():
        if name != "t0":
            model.fixed(name, value)
    model.photometry(reference="I")
    for dataset in datasets:
        model.prior(f"Fs_{dataset.name}", moasarc.LogNormal(1., 1.))
        model.prior(f"Fb_{dataset.name}", moasarc.Normal(0., 5.))
        model.fixed(f"log_k_{dataset.name}", 0.)
    model.likelihood("gaussian")
    return model


def main():
    model = build_model()
    print("engines:", model.engine_diagnostics()["engines"])
    predictions = model.predict(PHYSICAL, diagnostics=True)
    for name, prediction in predictions.items():
        print(name, np.asarray(prediction.magnification),
              "status:", np.asarray(prediction.diagnostics["status"]))
    target = model.compile(initial_values={"t0": 0.})
    value, gradient = target.value_and_grad(target.initial_position)
    assert np.isfinite(value) and np.isfinite(gradient).all()
    print("posterior and gradient are finite")
    # When sampling is actually wanted, use model.nuts(...) on this model.
    # It reuses the same dataset adapters; no manual native/FFI wiring needed.


if __name__ == "__main__":
    main()
