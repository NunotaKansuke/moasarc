"""Composable stellar-model building blocks.

The public ``StellarModel`` class is a small library namespace.  Its helpers
return ordinary callables that can be registered with ``BayesModel``; a
``StellarModel`` instance is never part of a Bayesian model configuration.
"""

from __future__ import annotations

from typing import Any


class StellarModel:
    """Factories for source-star model functions.

    The class is intentionally a library facade rather than a component to
    pass to :class:`~moasarc.BayesModel`.  Users can use one of these
    factories for a standard stellar relation, or write and register an
    ordinary function directly when calibration or extinction handling is
    dataset-specific.
    """

    @staticmethod
    def surface_brightness_relation(
        source_vi0,
        source_i0,
        *,
        a0=0.5014135,
        a1=0.41968496,
        intrinsic_ln_scatter=0.051,
    ):
        """Return conditional log-theta parameters from dereddened photometry.

        The adopted relation is

        ``log10(2 theta_star / mas) = a0 + a1 * (V-I)_S,0 - 0.2 * I_S,0``.

        The return value is ``(log_centre, log_sigma)`` for the conditional
        distribution of ``theta_star`` in mas.  Instrumental-flux calibration
        and red-clump dereddening deliberately happen outside this formula.
        """

        import jax.numpy as jnp

        if (
            isinstance(intrinsic_ln_scatter, (int, float))
            and intrinsic_ln_scatter <= 0
        ):
            raise ValueError("intrinsic_ln_scatter must be positive")
        log10_two_theta = a0 + a1 * source_vi0 - 0.2 * source_i0
        log_centre = jnp.log(0.5) + jnp.log(10.0) * log10_two_theta
        return log_centre, jnp.asarray(intrinsic_ln_scatter)

    @staticmethod
    def surface_brightness(
        source_photometry,
        *,
        a0=0.5014135,
        a1=0.41968496,
        intrinsic_ln_scatter=0.051,
    ):
        """Build a ``theta_star`` function from source photometry.

        ``source_photometry`` is called with the source-flux mapping supplied
        by ``BayesModel.theta_star`` and must return the dereddened pair
        ``(V-I, I)``.  Keeping that callback outside moasarc makes arbitrary
        calibration and red/dereddening code straightforward to express.

        The returned callable produces ``(log_centre, log_sigma)`` in the
        format accepted by ``model.theta_star(...)``.
        """

        if not callable(source_photometry):
            raise TypeError("source_photometry must be callable")

        # Validate the scalar configuration at construction time while
        # keeping the actual evaluation JAX-compatible.
        StellarModel.surface_brightness_relation(
            0.0,
            0.0,
            a0=a0,
            a1=a1,
            intrinsic_ln_scatter=intrinsic_ln_scatter,
        )

        def relation(source_flux: dict[str, Any]):
            source_vi0, source_i0 = source_photometry(source_flux)
            return StellarModel.surface_brightness_relation(
                source_vi0,
                source_i0,
                a0=a0,
                a1=a1,
                intrinsic_ln_scatter=intrinsic_ln_scatter,
            )

        relation.__name__ = "surface_brightness"
        relation.__qualname__ = "StellarModel.surface_brightness.<locals>.relation"

        def metadata():
            return {
                "kind": "surface_brightness",
                "source_photometry": "user_callable",
                "a0": a0,
                "a1": a1,
                "intrinsic_ln_scatter": intrinsic_ln_scatter,
            }

        relation.metadata = metadata
        return relation


__all__ = ["StellarModel"]
