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
def _at_parameters(state, meta, model, inputs):
    """Substitute the estimated parameters without mutating the row model."""
    inertia, inverse = model[1], model[2]
    if meta[1]:
        inertia = _build_inertia(state[meta[2] : meta[2] + 6])
        inverse = np.ascontiguousarray(np.linalg.inv(inertia))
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
def propagate_point(
    q: np.ndarray,
    w: np.ndarray,
    state: np.ndarray,
    meta: np.ndarray,
    model: tuple[np.ndarray, ...],
    inputs: tuple[np.ndarray, ...],
    dt: float,
) -> tuple[np.ndarray, np.ndarray]:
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
def predict_mekf(
    q: np.ndarray,
    w: np.ndarray,
    state: np.ndarray,
    p: np.ndarray,
    psd: np.ndarray,
    aug_psd: np.ndarray,
    meta: np.ndarray,
    model: tuple[np.ndarray, ...],
    inputs: tuple[np.ndarray, ...],
    dt: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Linearize the same dynamics used for the mean, including parameter errors."""
    q_next, w_next = propagate_point(q, w, state, meta, model, inputs, dt)
    local, interval = _at_parameters(state, meta, model, inputs)
    phi6, qd = discrete_noise(q, w, psd, local, interval, dt)
    n = 6 + state.size
    # Only these six rows are built: a parameter is a random walk.
    top = np.zeros((6, n))
    top[:, :6] = phi6
    # Only the physical parameters drive angular acceleration.
    first = 6 + meta[0]
    if first < n:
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
        top[:, first:] = matrix_exponential(f * dt)[:6, first:]
    walk = aug_psd[: state.size] * dt
    return q_next, w_next, state.copy(), propagate_covariance(top, p, qd, walk)


@njit(cache=True, nogil=True)
def propagate_covariance(
    top: np.ndarray, p: np.ndarray, noise: np.ndarray, parameter_noise: np.ndarray
) -> np.ndarray:
    """Covariance after a six-state transition with random-walk parameters.

    The parameters behind the six attitude and rate errors do not move in a
    prediction and their noise is independent of everything else. The
    function takes only what that model has, so no other transition or noise
    can be passed to it:

    - ``top`` (6 x n): the first six rows of the transition. The other rows
      are identity rows and are not an argument.
    - ``p`` (n x n): the prior covariance.
    - ``noise`` (6 x 6): the process noise of the attitude and rate errors.
    - ``parameter_noise`` (n - 6): the variance added to each parameter.

    The result is ``Phi p Phi^T + Q`` made symmetric, with
    ``Phi = [[top], [0, I]]`` and ``Q = blkdiag(noise, diag(parameter_noise))``.
    Only the first six rows and columns change, plus the parameter diagonal.
    A parameter with its own dynamics or with noise correlated with another
    state needs the dense product, not this function.
    """
    n = p.shape[0]
    if p.ndim != 2 or p.shape[1] != n or n < 6:
        raise ValueError("covariance must be n x n with n >= 6")
    if top.ndim != 2 or top.shape[0] != 6 or top.shape[1] != n:
        raise ValueError("transition must be the six attitude and rate rows, 6 x n")
    if noise.ndim != 2 or noise.shape[0] != 6 or noise.shape[1] != 6:
        raise ValueError("noise must be the 6 x 6 attitude and rate block")
    if parameter_noise.ndim != 1 or parameter_noise.shape[0] != n - 6:
        raise ValueError("parameter_noise must hold one variance per parameter")

    for i in range(6, n):
        for j in range(i):
            if p[i, j] != p[j, i]:
                # Keep the dense calculation for an asymmetric incoming
                # matrix. The identity rows are written here, not passed in.
                phi = np.eye(n)
                phi[:6] = top
                added = np.zeros((n, n))
                added[:6, :6] = noise
                for k in range(6, n):
                    added[k, k] = parameter_noise[k - 6]
                full = phi @ p @ phi.T + added
                return 0.5 * (full + full.T)

    # The top rows of Phi @ p hold both the new cross covariance and
    # everything needed for the attitude and rate block.
    rows = top @ p
    attitude_rate = rows @ top.T
    predicted = p.copy()
    for i in range(6):
        for j in range(i + 1):
            value = 0.5 * (
                (attitude_rate[i, j] + noise[i, j]) + (attitude_rate[j, i] + noise[j, i])
            )
            predicted[i, j] = predicted[j, i] = value
        for j in range(6, n):
            predicted[i, j] = predicted[j, i] = rows[i, j]
    for i in range(6, n):
        predicted[i, i] += parameter_noise[i - 6]
    return predicted
