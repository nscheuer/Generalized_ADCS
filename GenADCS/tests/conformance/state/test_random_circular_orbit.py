"""``random_circular_orbital_state`` against closed-form circular-orbit relations.

For a circular orbit of radius r about a body with parameter mu:
|r| = r, r . v = 0, |v| = sqrt(mu / r), specific energy -mu / (2 r) and
specific angular momentum |r x v| = sqrt(mu r).
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pytest

from GenADCS.backends.shared.orbit_factory import random_circular_orbital_state

MU = 3.986004415e14  # IERS Conventions (2010), section 6.1
RADIUS = 6_878_137.0


@pytest.fixture(params=("Python", "C", "Rust"), ids=lambda name: name)
def backend(request: Any) -> str:
    return request.param


def _rv(state: Any) -> tuple[np.ndarray, np.ndarray]:
    return np.asarray(state.position, dtype=float), np.asarray(state.velocity, dtype=float)


@pytest.mark.parametrize("seed", [0, 1, 7, 12345])
def test_state_satisfies_circular_orbit_relations(backend: str, seed: int) -> None:
    r, v = _rv(random_circular_orbital_state(RADIUS, rng=seed, backend=backend))
    assert abs(np.linalg.norm(r) - RADIUS) <= 1e-9 * RADIUS
    assert abs(np.dot(r, v)) <= 1e-12 * np.linalg.norm(r) * np.linalg.norm(v)
    assert abs(np.linalg.norm(v) - math.sqrt(MU / RADIUS)) <= 1e-12 * math.sqrt(MU / RADIUS)
    energy = 0.5 * np.dot(v, v) - MU / np.linalg.norm(r)
    assert abs(energy + MU / (2.0 * RADIUS)) <= 1e-12 * MU / RADIUS
    h = np.linalg.norm(np.cross(r, v))
    assert abs(h - math.sqrt(MU * RADIUS)) <= 1e-12 * math.sqrt(MU * RADIUS)


def test_seed_is_reproducible_and_matches_across_backends() -> None:
    states = [_rv(random_circular_orbital_state(RADIUS, rng=42, backend=b)) for b in ("Python", "C", "Rust")]
    for r, v in states[1:]:
        np.testing.assert_array_equal(r, states[0][0])
        np.testing.assert_array_equal(v, states[0][1])
    again = _rv(random_circular_orbital_state(RADIUS, rng=42))
    np.testing.assert_array_equal(again[0], states[0][0])
    other = _rv(random_circular_orbital_state(RADIUS, rng=43))
    assert not np.allclose(other[0], states[0][0])


def test_draw_order_matches_two_normal_draws() -> None:
    # r_hat from the first standard-normal triple, v from the second projected
    # onto the tangent plane (the 0.2.2 recipe), worked out here directly.
    gen = np.random.default_rng(5)
    x = gen.standard_normal(3)
    y = gen.standard_normal(3)
    r_hat = x / np.linalg.norm(x)
    t = y - np.dot(y, r_hat) * r_hat
    r, v = _rv(random_circular_orbital_state(RADIUS, rng=np.random.default_rng(5)))
    np.testing.assert_allclose(r, RADIUS * r_hat, rtol=1e-15, atol=0)
    np.testing.assert_allclose(v, math.sqrt(MU / RADIUS) * t / np.linalg.norm(t), rtol=1e-15, atol=0)


def test_epoch_and_mu_are_kept(backend: str) -> None:
    state = random_circular_orbital_state(RADIUS, 2_460_000.25, rng=3, backend=backend)
    assert state.julian_date == 2_460_000.25
    default = random_circular_orbital_state(RADIUS, rng=3, backend=backend)
    assert default.julian_date == 2451545.0 + 0.22 * 36525.0
    moon_mu = 4.9048695e12
    _, v = _rv(random_circular_orbital_state(2.0e6, rng=3, backend=backend, mu=moon_mu))
    assert abs(np.linalg.norm(v) - math.sqrt(moon_mu / 2.0e6)) <= 1e-12 * np.linalg.norm(v)


@pytest.mark.parametrize("radius", [0.0, -1.0, math.inf, math.nan])
def test_invalid_radius_raises(radius: float) -> None:
    with pytest.raises(ValueError):
        random_circular_orbital_state(radius, rng=0)


def test_unknown_backend_raises() -> None:
    with pytest.raises(ValueError):
        random_circular_orbital_state(RADIUS, rng=0, backend="python")
