"""Two-body Kepler step with universal variables (Numba kernel).

Kept under ``helpers`` so that both the orbital propagators and the attitude
goals can use it without importing each other.

Use GCRF position in m, velocity in m/s and time step in seconds.
See docs/source/CONVENTIONS.md.
"""

import math

import numpy as np
from numba import njit


@njit(cache=True, nogil=True)
def _stumpff(z: float) -> tuple[float, float]:
    if z > 1e-8:
        root = math.sqrt(z)
        return (1.0 - math.cos(root)) / z, (root - math.sin(root)) / root**3
    if z < -1e-8:
        root = math.sqrt(-z)
        return (math.cosh(root) - 1.0) / -z, (math.sinh(root) - root) / root**3
    return 0.5 - z / 24.0 + z * z / 720.0, 1.0 / 6.0 - z / 120.0 + z * z / 5040.0


@njit(cache=True, nogil=True)
def keplerian_step(
    position: np.ndarray, velocity: np.ndarray, mu: float, dt: float
) -> tuple[np.ndarray, np.ndarray]:
    """Return two-body position and velocity after ``dt`` seconds, in SI units."""
    radius = np.linalg.norm(position)
    if radius <= 0.0:
        raise ValueError("orbital position must have positive radius")
    root_mu = math.sqrt(mu)
    radial_speed = np.dot(position, velocity) / radius
    alpha = 2.0 / radius - np.dot(velocity, velocity) / mu
    chi = root_mu * dt * (abs(alpha) if abs(alpha) > 1e-12 else 1.0 / radius)
    for _ in range(100):
        z = alpha * chi * chi
        c, s = _stumpff(z)
        residual = (
            radius * radial_speed / root_mu * chi * chi * c
            + (1.0 - alpha * radius) * chi**3 * s
            + radius * chi
            - root_mu * dt
        )
        derivative = (
            radius * radial_speed / root_mu * chi * (1.0 - z * s)
            + (1.0 - alpha * radius) * chi * chi * c
            + radius
        )
        change = residual / derivative
        chi -= change
        if abs(change) <= 1e-12 * max(1.0, abs(chi)):
            break
    else:
        raise RuntimeError("Keplerian universal anomaly did not converge")

    z = alpha * chi * chi
    c, s = _stumpff(z)
    f = 1.0 - chi * chi * c / radius
    g = dt - chi**3 * s / root_mu
    next_position = f * position + g * velocity
    next_radius = np.linalg.norm(next_position)
    f_dot = root_mu / (next_radius * radius) * (z * s - 1.0) * chi
    g_dot = 1.0 - chi * chi * c / next_radius
    return next_position, f_dot * position + g_dot * velocity
