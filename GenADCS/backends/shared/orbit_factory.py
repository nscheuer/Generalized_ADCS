r"""Seeded random circular-orbit initial states for any backend.

``random_circular_orbital_state`` draws a uniformly random circular orbit of a
given radius, as ``create_random_circular_os`` did in ``ADCS`` 0.2.2:

.. math::

    \hat{\mathbf{r}} = \frac{\mathbf{x}}{\|\mathbf{x}\|},\quad
    \mathbf{v}_{t} = \mathbf{y} - (\mathbf{y}\cdot\hat{\mathbf{r}})\hat{\mathbf{r}},\quad
    \mathbf{r} = r\,\hat{\mathbf{r}},\quad
    \mathbf{v} = \sqrt{\mu / r}\;\frac{\mathbf{v}_{t}}{\|\mathbf{v}_{t}\|}

with :math:`\mathbf{x}, \mathbf{y} \sim \mathcal{N}(0, I_3)` drawn in that
order. It is a setup helper: it runs once in NumPy, outside any simulation
loop, and returns the selected backend's ``OrbitalState``.
"""

from __future__ import annotations

import math
from importlib import import_module
from typing import Any

import numpy as np

from .backend_names import normalize_backend
from .earth_constants import EARTH_MU_M3_S2

__all__ = ["random_circular_orbital_state"]

# ADCS 0.2.2 defaulted to J2000 = 0.22 Julian centuries: 2451545.0 + 0.22 * 36525.
DEFAULT_JULIAN_DATE = 2459580.5

_STATE_MODULES = {
    "Python": "GenADCS.backends.python.state",
    "C": "GenADCS.backends.cpp.state",
    "Rust": "GenADCS.backends.rust.state",
}


def random_circular_orbital_state(
    radius: float,
    julian_date: float = DEFAULT_JULIAN_DATE,
    *,
    rng: int | np.random.Generator | None = None,
    backend: str = "Python",
    mu: float = EARTH_MU_M3_S2,
    ephemeris: Any = None,
) -> Any:
    r"""Return an ``OrbitalState`` on a random circular orbit of radius ``radius``.

    :param radius: Orbit radius in meters (from the central body's center).
    :type radius: float
    :param julian_date: Epoch Julian date; the default equals 0.2.2's ``J2000=0.22``.
    :type julian_date: float
    :param rng: Integer seed, NumPy ``Generator``, or ``None`` for a fresh unseeded generator.
    :type rng: int | numpy.random.Generator | None
    :param backend: ``"Python"``, ``"C"`` (or ``"cpp"``) or ``"Rust"`` (or ``"rust"``).
    :type backend: str
    :param mu: Gravitational parameter in m^3/s^2 (TT-compatible Earth by default).
    :type mu: float
    :param ephemeris: Optional ephemeris passed to ``OrbitalState.from_cartesian``.
    :return: The backend's ``OrbitalState`` with ``|r| = radius`` and ``|v| = sqrt(mu / radius)``.
    :raises ValueError: If ``radius`` or ``mu`` is not finite and positive.

    Example::

        from GenADCS import random_circular_orbital_state
        state = random_circular_orbital_state(6_878_137.0, rng=7, backend="Rust")
    """
    radius = float(radius)
    mu = float(mu)
    if not math.isfinite(radius) or radius <= 0.0:
        raise ValueError("radius must be finite and positive")
    if not math.isfinite(mu) or mu <= 0.0:
        raise ValueError("mu must be finite and positive")
    module = import_module(_STATE_MODULES[normalize_backend(backend)])
    generator = rng if isinstance(rng, np.random.Generator) else np.random.default_rng(rng)

    r_hat = generator.standard_normal(3)
    r_hat /= np.linalg.norm(r_hat)
    v_rand = generator.standard_normal(3)
    v_tan = v_rand - np.dot(v_rand, r_hat) * r_hat
    v_hat = v_tan / np.linalg.norm(v_tan)

    position = radius * r_hat
    velocity = math.sqrt(mu / radius) * v_hat
    return module.OrbitalState.from_cartesian(position, velocity, julian_date, ephemeris)
