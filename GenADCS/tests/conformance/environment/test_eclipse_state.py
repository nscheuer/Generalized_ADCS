"""Apparent disc overlap from numerical integration of vertical slices."""

import math
from importlib import import_module

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.spatial.transform import Rotation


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


def _cap(radius: float, height: float) -> float:
    """Integrate vertical slices from the limb to a chord at the given depth."""

    def width(depth: float) -> float:
        return 2.0 * math.sqrt(depth * (2.0 * radius - depth))

    return quad(width, 0.0, height, epsabs=0.0, epsrel=1e-10)[0]


@pytest.mark.parametrize("backend", ("python", "cpp", "rust"))
@pytest.mark.parametrize("side", (-1, 1), ids=("inner", "outer"))
@pytest.mark.parametrize("rotvec", ([0.0, 0.0, 0.0], [0.4, -1.2, 0.6]))
def test_eclipse_contacts(backend: str, side: int, rotvec: list[float]) -> None:
    api = import_module(f"GenADCS.backends.{backend}.environment.ephemeris")
    rotation = Rotation.from_rotvec(rotvec)
    distance, earth_radius = 6_728_137.0, 6_378_137.0
    au, sun_radius = 1.52e11, 695_700_000.0
    r = rotation.apply([-distance, 0.0, 0.0])
    alpha = math.asin(sun_radius / au)
    beta = math.asin(earth_radius / distance)
    contact = beta + side * alpha

    def at(separation: float) -> tuple[float, bool, bool]:
        ray = rotation.apply([math.cos(separation), math.sin(separation), 0.0])
        return api.eclipse_state(r, r + au * ray, earth_radius, sun_radius)

    endpoint = (0.0, True, False) if side < 0 else (1.0, False, False)
    assert at(contact) == endpoint
    assert at(contact + side * 1e-12) == endpoint

    # Move into penumbra. The chord cuts off two small caps. Their heights
    # sum to delta at external contact and differ by delta at internal contact.
    previous = 0.0
    for delta in (1e-12, 1e-10, 1e-9, 1e-8, 1e-7, 1e-6):
        separation = contact - side * delta
        light, total, partial = at(separation)
        assert not total and partial
        change = light if side < 0 else 1.0 - light
        assert change > previous
        previous = change

        solar_height = delta * (2.0 * beta - side * delta) / (2.0 * separation)
        earth_height = delta * (2.0 * alpha - delta) / (2.0 * separation)
        area = _cap(alpha, solar_height) + side * _cap(beta, earth_height)
        assert change == pytest.approx(area / (math.pi * alpha**2), abs=2e-15, rel=1e-8)


@pytest.mark.parametrize("backend", ("python", "cpp", "rust"))
def test_equal_discs_resolve_small_separation(backend: str) -> None:
    api = import_module(f"GenADCS.backends.{backend}.environment.ephemeris")
    r = np.array([-10.0, 0.0, 0.0])
    assert api.eclipse_state(r, np.array([90.0, 0.0, 0.0]), 1.0, 10.0) == (
        0.0,
        True,
        False,
    )
    # The visible area is twice the central strip from x=0 to d/2.
    d = 1e-10
    angle = math.asin(0.1)
    sun = r + 100.0 * np.array([math.cos(d), math.sin(d), 0.0])
    visible = 4.0 * quad(lambda x: math.sqrt(angle**2 - x**2), 0.0, d / 2)[0]
    light, total, partial = api.eclipse_state(r, sun, 1.0, 10.0)
    assert not total and partial
    assert light == pytest.approx(visible / (math.pi * angle**2), abs=1e-15)


@pytest.mark.parametrize("backend", ("python", "cpp", "rust"))
def test_annular_contact(backend: str) -> None:
    api = import_module(f"GenADCS.backends.{backend}.environment.ephemeris")
    r = np.array([-20.0, 0.0, 0.0])
    alpha, beta = math.asin(0.1), math.asin(0.05)
    annular = 1.0 - (beta / alpha)**2
    for delta in (-1e-6, 0.0, 1e-6):
        d = alpha - beta + delta
        sun = r + 100.0 * np.array([math.cos(d), math.sin(d), 0.0])
        light, total, partial = api.eclipse_state(r, sun, 1.0, 10.0)
        assert not total and partial
        if delta > 0.0:
            assert light > annular
        else:
            assert light == pytest.approx(annular, abs=1e-15)
