"""Check the default orbit filter against an independently evaluated equatorial step."""

import math
from importlib import import_module

import numpy as np
import pytest


@pytest.mark.parametrize("backend", ["python", "cpp", "rust"])
@pytest.mark.parametrize("degree", [0, 2])
def test_orbit_ekf_equatorial_step(backend: str, degree: int) -> None:
    api = import_module(f"GenADCS.backends.{backend}.hardware.ADCS_subsystem")
    # IERS Conventions (2010) sec. 6.1 and tide-free EGM2008 C20.
    mu = 3.986004415e14
    radius = 6_378_136.3
    j2 = math.sqrt(5.0) * 0.484165143790815e-3 if degree else 0.0
    r = 6_878_137.0
    x = np.array([r, 0.0, 0.0, 0.0, math.sqrt(mu / r), 0.0])
    step = 10.0
    jd = 2461000.5

    def derivative(state: np.ndarray) -> np.ndarray:
        # z stays zero, so the J2 perturbation is purely radial.
        distance = math.hypot(*state[:3])
        factor = -mu / distance**3 * (1.0 + 1.5 * j2 * (radius / distance) ** 2)
        return np.concatenate((state[3:], factor * state[:3]))

    k1 = derivative(x)
    k2 = derivative(x + 0.5 * step * k1)
    k3 = derivative(x + 0.5 * step * k2)
    k4 = derivative(x + step * k3)
    expected = x + (step / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
    ekf = api.OrbitEKF(x[:3], x[3:], np.eye(6), np.zeros((6, 6)), gravity_degree=degree)
    missing, noise = [np.full(6, np.nan)], [np.eye(6)]
    state = ekf.update(ekf.prepare(), missing, noise, 0.0, jd)
    state = ekf.update(state, missing, noise, step, jd + step / 86400.0)
    np.testing.assert_allclose(state.position, expected[:3], rtol=0.0, atol=1e-8)
    np.testing.assert_allclose(state.velocity, expected[3:], rtol=0.0, atol=1e-10)
