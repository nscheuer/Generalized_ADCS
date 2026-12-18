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
    # Avoid cancellation in both numerators. At |z| <= 0.01 the next
    # Taylor terms are smaller than 3e-19, below double precision here.
    if abs(z) <= 0.01:
        c = 0.5 - z * (1 / 24 - z * (1 / 720 - z * (1 / 40320 - z / 3628800)))
        s = 1 / 6 - z * (1 / 120 - z * (1 / 5040 - z * (1 / 362880 - z / 39916800)))
        return c, s
    root = math.sqrt(abs(z))
    if z > 0.0:
        half_sine = math.sin(0.5 * root)
        return 2.0 * half_sine**2 / z, (root - math.sin(root)) / root**3
    half_sinh = math.sinh(0.5 * root)
    return 2.0 * half_sinh**2 / -z, (math.sinh(root) - root) / root**3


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
    # Apply the increments before rounding the result. Forming f and
    # g_dot near one loses a small part of the radial correction every step.
    f_minus_one = -chi * chi * c / radius
    g = dt - chi**3 * s / root_mu
    next_position: np.ndarray = position + (f_minus_one * position + g * velocity)
    next_radius = np.linalg.norm(next_position)
    f_dot = root_mu / (next_radius * radius) * (z * s - 1.0) * chi
    g_dot_minus_one = -chi * chi * c / next_radius
    return next_position, velocity + (f_dot * position + g_dot_minus_one * velocity)
