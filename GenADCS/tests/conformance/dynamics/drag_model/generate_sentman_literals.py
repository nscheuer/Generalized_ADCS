"""Print the expected values stored as literals in the native Sentman tests.

Run from the repository root:

    python -m GenADCS.tests.conformance.dynamics.drag_model.generate_sentman_literals

The panel forces come from the quadrature reference in ``sentman_reference``.
The erf/erfc table comes from a 60-digit Taylor series in ``decimal``, which
needs neither SciPy nor the code under test.
"""

from __future__ import annotations

import math
from decimal import Decimal, getcontext

import numpy as np

from GenADCS.tests.conformance.dynamics.drag_model.sentman_reference import (
    body_force_torque,
    panel_force,
)

getcontext().prec = 60

# Default 0.2.2 gas-surface parameters: T_inf, T_wall, alpha, m [amu].
PARAMETERS = (900.0, 300.0, 0.93, 16.0)
SPEED = 7600.0
DENSITY = 1.0e-11
AREA = 2.0
NORMAL = np.array([0.0, 0.0, 1.0])
ARM = np.array([0.3, -0.2, 0.5])
INCIDENCE_DEG = (0.0, 30.0, 60.0, 90.0, 180.0)
# Five-panel body of the propagator derivative tests, flying at 7600 m/s
# along body +x (identity attitude over the pole, where the co-rotating
# atmosphere is at rest).
BODY_VELOCITY = np.array([7600.0, 0.0, 0.0])
BODY_NORMALS = np.array([[1.0, 0.0, 0.0], [0.6, 0.0, 0.8], [0.0, 1.0, 0.0],
                         [-1.0, 0.0, 0.0], [0.48, 0.6, 0.64]])
BODY_ARMS = np.array([[0.1, 0.0, 0.0], [0.05, 0.02, 0.1], [0.0, 0.1, -0.05],
                      [-0.1, 0.01, 0.0], [0.2, 0.3, 0.1]])
BODY_AREAS = np.array([0.03, 0.02, 0.03, 0.03, 0.1])
ERF_POINTS = ("0", "0.25", "0.5", "1", "2", "3", "5", "-2")


def _pi() -> Decimal:
    # Recipe from the Python decimal documentation.
    getcontext().prec += 2
    three = Decimal(3)
    lasts, t, s, n, na, d, da = 0, three, 3, 1, 0, 0, 24
    while s != lasts:
        lasts = s
        n, na = n + na, na + 8
        d, da = d + da, da + 32
        t = (t * n) / d
        s += t
    getcontext().prec -= 2
    return +s


def decimal_erf(x: Decimal) -> Decimal:
    """erf(x) = 2/sqrt(pi) sum (-1)^k x^(2k+1) / (k! (2k+1))."""
    total, term, k = Decimal(0), x, 0
    while True:
        add = term / (2 * k + 1)
        if abs(add) < Decimal(10) ** -70:
            break
        total += add
        k += 1
        term = -term * x * x / k
    return 2 * total / _pi().sqrt()


def incidence_velocity(angle_deg: float) -> np.ndarray:
    angle = math.radians(angle_deg)
    return SPEED * np.array([math.sin(angle), 0.0, math.cos(angle)])


def main() -> None:
    for angle in INCIDENCE_DEG:
        force = panel_force(incidence_velocity(angle), DENSITY, NORMAL, AREA, *PARAMETERS)
        torque = np.cross(ARM, force)
        print(f"incidence {angle:5.1f} deg force  {float(force[0])!r}, {float(force[1])!r}, {float(force[2])!r}")
        print(f"incidence {angle:5.1f} deg torque {float(torque[0])!r}, {float(torque[1])!r}, {float(torque[2])!r}")
    force, torque = body_force_torque(BODY_VELOCITY, 1.0, BODY_NORMALS, BODY_ARMS, BODY_AREAS,
                                      *PARAMETERS)
    print(f"body per unit density force  {float(force[0])!r}, {float(force[1])!r}, {float(force[2])!r}")
    print(f"body per unit density torque {float(torque[0])!r}, {float(torque[1])!r}, {float(torque[2])!r}")
    for point in ERF_POINTS:
        x = Decimal(point)
        erf = decimal_erf(x)
        print(f"x={point:>5} erf={float(erf)!r} erfc={float(1 - erf)!r}")


if __name__ == "__main__":
    main()
