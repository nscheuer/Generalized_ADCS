"""Apparent disc overlap from numerical integration of vertical slices."""

import math
from importlib import import_module

import numpy as np
import pytest
from scipy.integrate import quad


@pytest.mark.parametrize("backend", ("python", "cpp", "rust"))
@pytest.mark.parametrize(
    "offset, umbra, penumbra",
    [
        (-1.2, True, False),
        (-0.7, False, True),
        (0.0, False, True),
        (0.6, False, True),
        (1.2, False, False),
    ],
)
def test_eclipse_state_across_limb(
    backend: str, offset: float, umbra: bool, penumbra: bool
) -> None:
    api = import_module(f"GenADCS.backends.{backend}.environment.ephemeris")
    au, sun_radius = 149_597_870_700.0, 695_700_000.0
    distance, earth_radius = 6_878_137.0, 6_378_137.0
    alpha = math.asin(sun_radius / au)
    beta = math.asin(earth_radius / distance)
    angle = beta + offset * alpha
    r = np.array([-distance, 0.0, 0.0])
    sun = r + au * np.array([math.cos(angle), math.sin(angle), 0.0])

    # In solar angular radii the Sun is a unit circle at the origin.
    # Earth's near edge lies at x = offset. Split at the common chord too.
    radius = beta / alpha
    center = radius + offset
    chord = (1.0 + center**2 - radius**2) / (2.0 * center)

    def overlap_height(x: float) -> float:
        earth = radius**2 - (x - center) ** 2
        return 2.0 * math.sqrt(max(0.0, min(1.0 - x * x, earth)))

    overlap, _ = quad(
        overlap_height, -1, 1, points=[offset, chord], epsabs=1e-11, epsrel=1e-11
    )
    fraction, total, partial = api.eclipse_state(r, sun, earth_radius, sun_radius)
    assert (total, partial) == (umbra, penumbra)
    assert fraction == pytest.approx(1 - overlap / math.pi, abs=5e-8)


@pytest.mark.parametrize("backend", ("python", "cpp", "rust"))
def test_annular_eclipse(backend: str) -> None:
    api = import_module(f"GenADCS.backends.{backend}.environment.ephemeris")
    # Seen from far away, Earth is centered inside the solar disc.
    r = np.array([-3.0e9, 0.0, 0.0])
    sun = np.array([147.0e9, 0.0, 0.0])
    radius_ratio = math.asin(6_378_137.0 / 3.0e9) / math.asin(695_700_000.0 / 150.0e9)
    fraction, total, partial = api.eclipse_state(r, sun, 6_378_137.0, 695_700_000.0)
    assert not total and partial
    assert fraction == pytest.approx(1.0 - radius_ratio**2, abs=1e-12)
