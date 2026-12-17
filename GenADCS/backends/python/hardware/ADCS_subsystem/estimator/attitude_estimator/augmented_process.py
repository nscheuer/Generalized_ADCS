"""Use the simulation's process model with the current augmented parameters.

The standalone predictors still accept an already resolved torque and momentum.
The simulation can instead evaluate actuator and disturbance torques at every
RK4 stage, using the estimator's own model and each sigma point's parameters.
"""

import numpy as np
from numba import njit

from GenADCS.backends.python.helpers.math.matrix_exponential import matrix_exponential

from .process_model import THRUSTER, discrete_noise, error_jacobians, propagate, rates


@njit(cache=True, nogil=True)
def _build_inertia(j6: np.ndarray) -> np.ndarray:
    j = np.empty((3, 3), dtype=np.float64)
    j[0, 0] = j6[0]
    j[1, 1] = j6[1]
    j[2, 2] = j6[2]
    j[0, 1] = j6[3]
    j[1, 0] = j6[3]
    j[0, 2] = j6[4]
    j[2, 0] = j6[4]
    j[1, 2] = j6[5]
    j[2, 1] = j6[5]
    return j


@njit(cache=True, nogil=True)
def _at_parameters(
    state: np.ndarray,
    meta: np.ndarray,
    model: tuple[np.ndarray, ...],
    inputs: tuple[np.ndarray, ...],
) -> tuple[tuple[np.ndarray, ...], tuple[np.ndarray, ...]]:
    """Substitute the estimated parameters without mutating the row model."""
    inertia, inverse = model[1], model[2]
    if meta[1]:
        inertia = _build_inertia(state[meta[2] : meta[2] + 6])
        bus = inertia.copy()
        wheel_axes = model[3]
        wheel_inertias = model[4]
        for i in range(wheel_axes.shape[0]):
            bus -= wheel_inertias[i] * np.outer(wheel_axes[i], wheel_axes[i])
        inverse = np.ascontiguousarray(np.linalg.inv(bus))
    dipole = model[12]
    if meta[3]:
        dipole = state[meta[4] : meta[4] + 3]
    # The last environment block is held body torque. Add the unknown
    # torque only to a copy, never to the next sigma point's input.
    flags = model[0]
    end = inputs[3]
    if meta[5]:
        flags = flags.copy()
        flags[1] |= THRUSTER
        end = end.copy()
        end[14:17] += state[meta[6] : meta[6] + 3]
    local = (flags, inertia, inverse) + model[3:12] + (dipole, model[13], model[14])
    return local, (inputs[0], inputs[1], inputs[2], end)


@njit(cache=True, nogil=True)
def propagate_point(q, w, state, meta, model, inputs, dt):
    local, interval = _at_parameters(state, meta, model, inputs)
    return propagate(q, w, local, interval, dt)


@njit(cache=True, nogil=True)
def process_noise(q, w, state, meta, psd, aug_psd, model, inputs, dt):
    """Discretize acceleration and held command noise once, at the prior mean."""
    local, interval = _at_parameters(state, meta, model, inputs)
    phi, qd = discrete_noise(q, w, psd, local, interval, dt)
    noise = np.zeros((6 + state.size, 6 + state.size))
    noise[:6, :6] = qd
    for j in range(state.size):
        noise[6 + j, 6 + j] = aug_psd[j] * dt
    return phi, noise


@njit(cache=True, nogil=True)
def _acceleration(q, w, state, meta, model, inputs):
    local, interval = _at_parameters(state, meta, model, inputs)
    return rates(q, w, interval[1], local, interval, 0.0)[0]


@njit(cache=True, nogil=True)
def predict_mekf(q, w, state, p, psd, aug_psd, meta, model, inputs, dt):
    """Linearize the same dynamics used for the mean, including parameter errors."""
    q_next, w_next = propagate_point(q, w, state, meta, model, inputs, dt)
    phi6, noise = process_noise(q, w, state, meta, psd, aug_psd, model, inputs, dt)
    n = 6 + state.size
    phi = np.eye(n)
    phi[:6, :6] = phi6
    # Only the physical parameters drive angular acceleration.
    first = 6 + meta[0]
    if first < n:
        local, interval = _at_parameters(state, meta, model, inputs)
        f = np.zeros((n, n))
        f[:6, :6] = error_jacobians(q, w, local, interval)[0]
        for j in range(meta[0], state.size):
            delta = 1e-6 * max(1.0, abs(state[j]))
            plus, minus = state.copy(), state.copy()
            plus[j] += delta
            minus[j] -= delta
            fp = _acceleration(q, w, plus, meta, model, inputs)
            fm = _acceleration(q, w, minus, meta, model, inputs)
            f[3:6, 6 + j] = (fp - fm) / (2.0 * delta)
        phi[:6, first:] = matrix_exponential(f * dt)[:6, first:]
    predicted = phi @ p @ phi.T + noise
    return q_next, w_next, state.copy(), 0.5 * (predicted + predicted.T)
