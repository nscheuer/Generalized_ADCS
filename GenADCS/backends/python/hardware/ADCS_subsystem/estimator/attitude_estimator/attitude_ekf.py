"""Seven-state quaternion EKF. Numerical work stays in Numba kernels."""

import numpy as np
from numba import njit

from GenADCS.backends.python.helpers.math.rotations.quaternion.algebra import (
    conjugate, multiply, normalize_quaternion,
)
from GenADCS.backends.python.helpers.math.rotations.quaternion.conversions import quaternion_to_dcm
from GenADCS.backends.python.helpers.math.rotations.quaternion.interpolation import (
    quaternion_to_rotation_vector, rotation_vector_to_quaternion,
)
from GenADCS.backends.python.helpers.math.derivatives import quaternion_normalization_jacobian
from GenADCS.backends.python.helpers.math.rotations.sensor_kernels import (
    quaternion_error_jacobian,
    so3_left_jacobian,
    so3_left_jacobian_inverse,
)
from .base import AttitudeFilter
from .direction_updates import update_one as update_direction
from .process_model import (
    acceleration_noise,
    held_command_noise,
    propagate_sensitivity,
    quaternion_error_basis,
    substeps,
)
from .innovation import attitude_nees, innovation_nis, innovation_solve, report_skipped_update


class AttitudeEKF(AttitudeFilter):
    """Full quaternion state ``[q (scalar first), body rate]`` with 7x7 covariance.

    The mean is propagated with the rigid-body dynamics model by default
    (``propagation="dynamics"``) or at constant rate (``"constant_rate"``).
    """

    COVARIANCE_SIZE = 7


@njit(cache=True, nogil=True)
def constant_rate_transition(
    q: np.ndarray, w: np.ndarray, dt: float
) -> tuple[np.ndarray, np.ndarray]:
    r"""``(q+, F)`` of ``q+ = normalize(Exp(-w dt) q)``, ``w+ = w`` in the raw seven-state.

    ``q`` maps inertial to body, so a body rate ``w`` turns it by ``-w dt``.
    With ``p = Exp(-w dt) q``: ``d q+ / d q = N(p) L(Exp(-w dt))``, where
    ``N`` is the normalisation Jacobian and ``L`` the left-product matrix;
    a rate change ``dw`` turns ``q+`` by the left error
    ``-J_l(-w dt) dt dw`` (``J_l`` the SO(3) left Jacobian), so
    ``d q+ / d w = -G(q+) J_l(-w dt) dt``; ``d w+ / d w = I``. ``q+`` is
    put in the hemisphere of ``q``, with ``F``'s quaternion rows.
    """
    rotation = -w * dt
    increment = rotation_vector_to_quaternion(rotation)
    product = multiply(increment, q)
    q_next = normalize_quaternion(product)
    left = np.empty((4, 4))
    left[0, 0] = increment[0]
    left[0, 1:4] = -increment[1:4]
    left[1:4, 0] = increment[1:4]
    left[1:4, 1:4] = increment[0] * np.eye(3) + _skew(increment[1:4])
    f = np.eye(7)
    f[:4, :4] = quaternion_normalization_jacobian(product) @ left
    f[:4, 4:] = -dt * (quaternion_error_basis(q_next) @ so3_left_jacobian(rotation))
    if np.dot(q_next, q) < 0.0:
        q_next = -q_next
        f[:4] = -f[:4]
    return q_next, f


@njit(cache=True, nogil=True)
def predict(
    q: np.ndarray,
    w: np.ndarray,
    p: np.ndarray,
    acceleration_psd: np.ndarray,
    dt: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if not np.isfinite(dt) or dt < 0.0:
        raise ValueError("dt must be finite and nonnegative")
    q_next, f = constant_rate_transition(q, w, dt)
    # Continuous white angular acceleration, integrated in attitude/rate error
    # coordinates then lifted to the four-component quaternion tangent space.
    q6 = np.zeros((6, 6))
    q6[:3, :3] = acceleration_psd * (dt**3 / 3.0)
    q6[:3, 3:] = -acceleration_psd * (dt**2 / 2.0)
    q6[3:, :3] = q6[:3, 3:]
    q6[3:, 3:] = acceleration_psd * dt
    result = f @ p @ f.T + _lift(q_next) @ q6 @ _lift(q_next).T
    result = _tangent_covariance(q_next, result)
    return q_next, w.copy(), 0.5 * (result + result.T)


@njit(cache=True, nogil=True)
def dynamics_transition(
    q: np.ndarray,
    w: np.ndarray,
    model: tuple[np.ndarray, ...],
    inputs: tuple[np.ndarray, ...] | None,
    dt: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    r"""``(q+, w+, F, Gamma)``: the RK4 step and its exact raw seven-state derivative.

    The mean is ``process_model.propagate`` of ``(q / |q|, w)`` with the
    substep count of the prior rate. ``F = S blkdiag(N(q), I)`` and
    ``Gamma = d[q+, w+] / du``, where ``S`` is the derivative of the RK4 step
    (``process_model.propagate_sensitivity``) and ``N`` the normalisation
    Jacobian. ``q+`` is put in the hemisphere of ``q``.
    """
    unit = normalize_quaternion(q)
    seed = np.zeros((7, 7))
    seed[:4, :4] = quaternion_normalization_jacobian(q)
    seed[4:, 4:] = np.eye(3)
    q_next, w_next, sensitivity = propagate_sensitivity(
        unit, w, seed, model, inputs, dt, substeps(w, dt), np.zeros(8, dtype=np.int64), 0
    )
    f = np.ascontiguousarray(sensitivity[:, :7])
    gamma = np.ascontiguousarray(sensitivity[:, 7:])
    if np.dot(q_next, q) < 0.0:
        q_next = -q_next
        f[:4] = -f[:4]
        gamma[:4] = -gamma[:4]
    return q_next, w_next, f, gamma


@njit(cache=True, nogil=True)
def predict_dynamics(
    q: np.ndarray,
    w: np.ndarray,
    p: np.ndarray,
    acceleration_psd: np.ndarray,
    dt: float,
    model: tuple[np.ndarray, ...],
    inputs: tuple[np.ndarray, ...] | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Propagate with the rigid-body process model.

    The transition is the exact derivative of the RK4 step in the full
    seven-state (:func:`dynamics_transition`). The process noise is the Van
    Loan error-state acceleration ``Qd``, lifted to the quaternion tangent
    space, plus the held actuator noise through the exact command columns.
    """
    if not np.isfinite(dt) or dt < 0.0:
        raise ValueError("dt must be finite and nonnegative")
    q_next, w_next, f, gamma = dynamics_transition(q, w, model, inputs, dt)
    q6 = acceleration_noise(normalize_quaternion(q), w, acceleration_psd, model, inputs, dt)
    lift = _lift(q_next)
    result = f @ p @ f.T + lift @ q6 @ lift.T + held_command_noise(gamma, model)
    result = _tangent_covariance(q_next, result)
    return q_next, w_next, 0.5 * (result + result.T)


@njit(cache=True, nogil=True)
def _lift(q: np.ndarray) -> np.ndarray:
    """``G(q)``: left attitude error to the quaternion tangent space."""
    lift = np.zeros((7, 6))
    lift[:4, :3] = quaternion_error_basis(q)
    lift[4:, 3:] = np.eye(3)
    return lift


@njit(cache=True, nogil=True)
def _skew(v):
    return np.array([[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]])


@njit(cache=True, nogil=True)
def _tangent_covariance(q: np.ndarray, p: np.ndarray) -> np.ndarray:
    projection = np.eye(7)
    projection[:4, :4] -= np.outer(q, q)
    result = projection @ p @ projection.T
    return 0.5 * (result + result.T)


@njit(cache=True, nogil=True)
def correct(
    q: np.ndarray,
    w: np.ndarray,
    p: np.ndarray,
    residual: np.ndarray,
    h: np.ndarray,
    covariance: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    # The additive update could turn a zero quaternion into a nonzero one.
    normalize_quaternion(q)
    s = h @ p @ h.T + covariance
    solved, ok = innovation_solve(s, h @ p)
    if not ok:
        raise ValueError("innovation covariance is singular")
    k = solved.T
    delta = k @ residual
    qn = normalize_quaternion(q + delta[:4])
    wn = w + delta[4:]
    a = np.eye(7) - k @ h
    pn = a @ p @ a.T + k @ covariance @ k.T
    pn = _tangent_covariance(qn, pn)
    return qn, wn, 0.5 * (pn + pn.T)


@njit(cache=True, nogil=True)
def _tracker_residual(q, measured, mount_q):
    predicted = multiply(mount_q, q)
    observation = measured.copy()
    if np.dot(observation, predicted) < 0.0:
        observation = -observation
    return quaternion_to_rotation_vector(multiply(observation, conjugate(predicted)))


@njit(cache=True, nogil=True)
def tracker_jacobian(q: np.ndarray, residual: np.ndarray, mount_q: np.ndarray) -> np.ndarray:
    """``H = -d residual / d q`` of :func:`_tracker_residual` in the raw components of ``q``.

    ``residual`` is that residual at ``q`` and ``mount_q`` the unit mounting
    quaternion. With ``P = M q`` and ``residual = Log(z P*)``, a left change
    ``Exp(e) q`` turns ``P`` into ``Exp(R(M) e) P``, so the residual becomes
    ``Log(Exp(residual) Exp(-R(M) e))``: ``-J_r(residual)^-1 R(M) e`` to
    first order, with ``J_r(v)^-1 = J_l(-v)^-1``. The raw components enter
    through ``quaternion_error_jacobian``, which includes the normalisation.
    """
    return (
        so3_left_jacobian_inverse(-residual)
        @ quaternion_to_dcm(mount_q)
        @ quaternion_error_jacobian(q)
    )


@njit(cache=True, nogil=True)
def _state_error_jacobian(q):
    jacobian = np.zeros((6, 7))
    jacobian[:3, 0] = -2.0 * q[1:]
    jacobian[:3, 1:4] = 2.0 * (q[0] * np.eye(3) + _skew(q[1:]))
    jacobian[3:, 4:] = np.eye(3)
    return jacobian


@njit(cache=True, nogil=True)
def step(
    q: np.ndarray,
    w: np.ndarray,
    p: np.ndarray,
    acceleration_psd: np.ndarray,
    dt: float,
    readings: np.ndarray,
    sensor_config: tuple[np.ndarray, ...],
    flags: int = 0,
    truth_q: np.ndarray | None = None,
    truth_w: np.ndarray | None = None,
    diagnostics: np.ndarray | None = None,
    references: np.ndarray | None = None,
    model: tuple[np.ndarray, ...] | None = None,
    inputs: tuple[np.ndarray, ...] | None = None,
    skipped: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Predict, then apply valid sensor readings one at a time in sensor-list order.

    ``skipped`` (one entry per sensor) counts the readings whose update was not
    possible (``skipped_measurements`` in ``ResultsFormat``); without it each one
    raises a ``RuntimeWarning``.
    """
    if model is not None and model[0][0] == 1:
        q, w, p = predict_dynamics(q, w, p, acceleration_psd, dt, model, inputs)
    else:
        q, w, p = predict(q, w, p, acceleration_psd, dt)
    (code, orientation, misalignment, bias, chol, _normal, _fov, _scalars,
     enabled, offsets, _counts, _starts) = sensor_config
    for i in range(code.size):
        if enabled[i] and (code[i] == 1 or code[i] == 3 or code[i] == 4 or code[i] == 5):
            q, w, p = update_direction(
                q, w, p, readings, sensor_config, references, True, i, flags, diagnostics, skipped
            )
            continue
        if not enabled[i] or (code[i] != 0 and code[i] != 2):
            continue
        kind = code[i]
        value = readings[offsets[i]:offsets[i] + (3 if kind == 0 else 4)]
        if kind == 2 and value.size == 4 and not np.any(value):
            continue
        if not np.all(np.isfinite(value)):
            continue
        mount_q = normalize_quaternion(multiply(misalignment[i], orientation[i]))
        mount = quaternion_to_dcm(mount_q)
        r = np.zeros((3, 3))
        for a in range(3):
            for b in range(3):
                for k in range(3):
                    r[a, b] += chol[i, a, k] * chol[i, b, k]
        h = np.zeros((3, 7))
        if kind == 0:
            h[:, 4:] = mount
            residual = value - bias[i, :3] - mount @ w
        else:
            residual = _tracker_residual(q, value, mount_q)
            h[:, :4] = tracker_jacobian(q, residual, mount_q)
        innovation = h @ p @ h.T + r
        solved, ok = innovation_solve(innovation, h @ p)
        if not ok:
            if skipped is not None:
                skipped[i] += 1.0
            else:
                report_skipped_update(i)
            continue
        gain = solved.T
        delta = gain @ residual
        try:
            q_next, w_next, p_next = correct(q, w, p, residual, h, r)
        except Exception:  # noqa: BLE001 - Numba allows only Exception; skip the reading
            if skipped is not None:
                skipped[i] += 1.0
            else:
                report_skipped_update(i)
            continue
        if diagnostics is not None:
            tangent_gain = _state_error_jacobian(q) @ gain
            if flags & 16:
                diagnostics[0:3] = residual
            if flags & 32:
                diagnostics[3:12] = innovation.ravel()
            if flags & 64:
                diagnostics[12] = innovation_nis(innovation, residual)
            if flags & 256:
                diagnostics[14:17] = residual - h @ delta
            if flags & 512:
                diagnostics[17:35] = tangent_gain.ravel()
        q, w, p = q_next, w_next, p_next
    if diagnostics is not None:
        if flags & 4:
            jacobian = _state_error_jacobian(q)[:3]
            diagnostics[35:44] = (jacobian @ p @ jacobian.T).ravel()
        if flags & 8:
            diagnostics[44:53] = p[4:, 4:].ravel()
        if flags & 128 and truth_q is not None and truth_w is not None:
            error = np.empty(6)
            error[:3] = quaternion_to_rotation_vector(multiply(truth_q, conjugate(q)))
            error[3:] = truth_w - w
            jacobian = _state_error_jacobian(q)
            covariance6 = jacobian @ p @ jacobian.T
            diagnostics[13] = attitude_nees(covariance6, error)
    return q, w, p
