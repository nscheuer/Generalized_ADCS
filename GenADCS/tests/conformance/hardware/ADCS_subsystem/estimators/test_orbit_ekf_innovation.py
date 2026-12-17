"""Orbit EKF innovation checks for an exact six-component measurement."""

from importlib import import_module

import numpy as np
import pytest


@pytest.mark.parametrize("backend", ["python", "cpp", "rust"])
@pytest.mark.parametrize("rank", [0, 5])
def test_orbit_ekf_rejects_singular_innovation(backend: str, rank: int) -> None:
    api = import_module(f"GenADCS.backends.{backend}.hardware.ADCS_subsystem")
    state = np.array([7e6, 0.0, 0.0, 0.0, 7500.0, 0.0])
    prior = np.diag([1.0] * rank + [0.0] * (6 - rank))
    zero = np.zeros((6, 6))
    ekf = api.OrbitEKF(state[:3], state[3:], prior, zero)
    # Even a zero residual requires a solvable innovation covariance.
    with pytest.raises((ValueError, np.linalg.LinAlgError), match="(?i)singular"):
        ekf.update(ekf.prepare(), [state], [zero], 0.0, 2461000.5)


@pytest.mark.parametrize("backend", ["python", "cpp", "rust"])
def test_orbit_ekf_accepts_small_nonzero_pivot(backend: str) -> None:
    api = import_module(f"GenADCS.backends.{backend}.hardware.ADCS_subsystem")
    state = np.array([7e6, 0.0, 0.0, 0.0, 7500.0, 0.0])
    prior = np.diag([1.0] * 5 + [1e-24])
    zero = np.zeros((6, 6))
    ekf = api.OrbitEKF(state[:3], state[3:], prior, zero)
    # S = P, so K = I regardless of the different position and velocity scales.
    reading = state + 1.0
    result = ekf.update(ekf.prepare(), [reading], [zero], 0.0, 2461000.5)
    np.testing.assert_allclose(result.position, reading[:3], rtol=0, atol=1e-12)
    np.testing.assert_allclose(result.velocity, reading[3:], rtol=0, atol=1e-12)
    np.testing.assert_allclose(result.covariance, zero, rtol=0, atol=1e-30)
