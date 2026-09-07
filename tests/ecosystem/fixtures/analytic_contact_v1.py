"""Analytic equal-mass binary cusp contact, not a smooth-gradient fixture.

For masses 1/2 at +/-1/2, a real critical image r obeys
  (1/2)/(r+1/2)^2 + (1/2)/(r-1/2)^2 = 1.
The outer positive solution has r^2 = 3/4 + sqrt(3)/2. Its source
cusp is c = r - r/(r^2-1/4). A source centered at c+rho touches
that cusp exactly in this algebraic construction. Native inputs are rounded
to binary64: they are a rounded analytic contact, not an exact float identity.
"""
from decimal import Decimal, localcontext


def geometry():
    with localcontext() as context:
        context.prec = 80
        radius = Decimal('.01')
        image = (Decimal(3)/4 + Decimal(3).sqrt()/2).sqrt()
        cusp = image - image/(image*image - Decimal('.25'))
        center = cusp + radius
        return image, cusp, center, radius


def public_inputs():
    _, _, center, radius = geometry()
    return (dict(t0=0., tE=1., u0=0., alpha=0., s=1., q=1.,
                 rho=float(radius)), [-float(center)])
