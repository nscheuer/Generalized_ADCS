"""Use the simulation's process model with the current augmented parameters.

The standalone predictors still accept an already resolved torque and momentum.
The simulation can instead evaluate actuator and disturbance torques at every
RK4 stage, using the estimator's own model and each sigma point's parameters.
"""

from typing import Any

import numpy as np
from numba import njit

from .process_model import (
    RESIDUAL_DIPOLE,
    THRUSTER,
    acceleration_noise,
    discrete_noise,
    error_transition,
    held_command_noise,
    parameter_rate_jacobian,
    propagate,
    rates,
)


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
def at_parameters(state: np.ndarray, meta: np.ndarray, model: Any, inputs: Any) -> tuple[Any, Any]:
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
    # Estimating the dipole switches its torque on; the simulation sets the
    # same flag. The last environment block is held body torque. Add the
    # unknown torque only to a copy, never to the next sigma point's input.
    dipole = model[12]
    flags = model[0]
    end = inputs[3]
    if meta[3] or meta[5]:
        flags = flags.copy()
    if meta[3]:
        dipole = state[meta[4] : meta[4] + 3]
        flags[1] |= RESIDUAL_DIPOLE
    if meta[5]:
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
    model: Any,
    inputs: Any,
    dt: float,
) -> tuple[np.ndarray, np.ndarray]:
    local, interval = at_parameters(state, meta, model, inputs)
    return propagate(q, w, local, interval, dt)


@njit(cache=True, nogil=True)
def process_noise(
    q: np.ndarray,
    w: np.ndarray,
    state: np.ndarray,
    meta: np.ndarray,
    psd: np.ndarray,
    aug_psd: np.ndarray,
    model: Any,
    inputs: Any,
    dt: float,
) -> np.ndarray:
    """Discretize acceleration and held command noise once, at the prior mean.

    The sigma-point filters' noise: ``process_model.discrete_noise`` of the
    six-state error (Van Loan acceleration noise plus the held command noise
    through the exact command columns of the prior mean's RK4 step, with the
    parameters ``state``), then a random walk per parameter.
    """
    local, interval = at_parameters(state, meta, model, inputs)
    qd = discrete_noise(q, w, psd, local, interval, dt)
    noise = np.zeros((6 + state.size, 6 + state.size))
    noise[:6, :6] = qd
    for j in range(state.size):
        noise[6 + j, 6 + j] = aug_psd[j] * dt
    return noise


@njit(cache=True, nogil=True)
def acceleration(
    q: np.ndarray, w: np.ndarray, state: np.ndarray, meta: np.ndarray, model: Any, inputs: Any
) -> np.ndarray:
    """Angular acceleration at the step start with the parameters ``state``."""
    local, interval = at_parameters(state, meta, model, inputs)
    return rates(q, w, interval[1], local, interval, 0.0)[0]


@njit(cache=True, nogil=True)
def parameter_jacobian(
    q: np.ndarray, w: np.ndarray, state: np.ndarray, meta: np.ndarray, model: Any, inputs: Any
) -> np.ndarray:
    r"""``d wdot / d state`` (3 x ``state.size``) of :func:`acceleration`.

    ``process_model.parameter_rate_jacobian`` at the step start: inertia
    ``M (-E_k wdot - w x E_k w + k r_b x E_k r_b)`` (the last term only with
    gravity gradient), residual dipole ``-M [B_b]x``, external torque ``M``,
    sensor biases zero, with ``M`` the inverse of the bus inertia
    ``J - sum J_i a_i a_i^T``, rebuilt from the estimated ``J``.
    """
    local, interval = at_parameters(state, meta, model, inputs)
    wdot = np.zeros(3)
    if meta[1]:
        wdot = rates(q, w, interval[1], local, interval, 0.0)[0]
    return parameter_rate_jacobian(q, w, wdot, local, interval, 0.0, meta, state.size)


@njit(cache=True, nogil=True)
def predict_mekf(
    q: np.ndarray,
    w: np.ndarray,
    state: np.ndarray,
    p: np.ndarray,
    psd: np.ndarray,
    aug_psd: np.ndarray,
    meta: np.ndarray,
    model: Any,
    inputs: Any,
    dt: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Linearize the same dynamics used for the mean, including parameter errors.

    The transition is the exact derivative of the RK4 step of
    :func:`propagate_point` (``process_model.error_transition``), with the
    parameter columns ``d x+ / d p`` from the same chain (zero for sensor
    biases) and identity for the parameters. The noise is the Van Loan
    acceleration noise, the held command noise through the exact command
    columns, and a random walk per parameter.
    """
    local, interval = at_parameters(state, meta, model, inputs)
    q_next, w_next, phi6, gamma, columns = error_transition(
        q, w, local, interval, dt, meta, state.size
    )
    top = np.empty((6, 6 + state.size))
    top[:, :6] = phi6
    top[:, 6:] = columns
    noise = acceleration_noise(q, w, psd, local, interval, dt) + held_command_noise(gamma, local)
    return q_next, w_next, state.copy(), propagate_covariance(top, p, noise, aug_psd * dt)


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
