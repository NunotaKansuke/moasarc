"""Check two synthetic joint-flux models without running a sampler."""

import numpy as np

import moasarc as m


def build_model(*, higher_order=False):
    epoch = 9500.0 if higher_order else 0.0
    lens = m.MicrolensModel()
    if higher_order:
        lens = m.MicrolensModel(
            parallax=True, terrestrial=True, orbital_motion="circular",
            xallarap="circular_elements", t_ref=epoch,
        )
    event = m.Event("synthetic", sky=m.SkyCoord(267.0, -34.0))
    for name, c in (("I", 0.0), ("R", 0.4)):
        event.add(m.LightCurveData(
            epoch + np.array([-0.02, 0.0, 0.02]), np.full(3, 4.0), np.full(3, 0.1),
            name=name, site=m.Site("ground", -30.0, -70.0),
            limb_darkening=m.LimbDarkening.linear(c),
        ))

    fixed = dict(tE=1.0, u0=0.2, alpha=0.3, s=1.2, q=0.1, rho=0.01)
    if higher_order:
        fixed.update(piEN=0.1, piEE=0.03, g1=0.001, g2=0.002, g3=0.003,
                     xi_1=0.01, xi_2=0.02, period_xa=100.0, inc_xa=0.4, peri_xa=0.2)
    return m.Model(
        m.System(lens),
        m.Photometry(event, flux="joint", reference="I",
                     source=m.LogNormal(1.0, 1.0), blend=m.Normal(0.0, 5.0)),
        priors={"t0": m.Normal(epoch, 0.02)},
        fixed=fixed,
    )


if __name__ == "__main__":
    for model in (build_model(), build_model(higher_order=True)):
        start = dict(t0=model.system.lens.t_ref or 0.0, Fs_I=1.0, Fs_R=1.0, Fb_I=0.0, Fb_R=0.0)
        print(model.summary())
        report = model.check(start)
        print(report)
        report.require()
        for name, curve in model.predict(start).items():
            print(name, np.asarray(curve.magnification))
