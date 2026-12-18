"""Estimator-side rigid-body process model for the attitude filters.

The plain and augmented attitude filters propagate their
mean by default using nominal inertia, the commanded
wheel torques and magnetorquer dipoles held over the step, the simulated
(true) wheel momentum as the augmented filters use (there is no wheel-speed
sensor model yet), and the disturbance torques the estimator is configured with.
Covariance uses the continuous error-state Jacobian (analytic in every
block, including the attitude derivative of the disturbance torques), Van
Loan discretization
of the angular-acceleration PSD, and the zero-order-hold actuator-noise term
(Markley and Crassidis 2014,
doi:10.1007/978-1-4939-0802-8; Van Loan 1978, doi:10.1109/TAC.1978.1101743).

Everything here is a Numba kernel on plain arrays. ``model`` is the tuple
built by :func:`process_model`; ``inputs`` is ``(commands, wheel_momentum,
environment_start, environment_end)`` for one prediction interval.

Environment vector layout (``ENVIRONMENT_SIZE`` entries, inertial frame):
``[0:3]`` position [m], ``[3:6]`` velocity relative to the atmosphere [m/s],
``[6:9]`` magnetic field [T] (NaN when no field model), ``[9:12]`` Sun
position [m], ``[12]`` density [kg/m^3], ``[13]`` illumination fraction,
``[14:17]`` thruster torque in body axes [N m]. Position, relative velocity
and field are interpolated linearly between the start and end of the step;
the rest is held at the end value.
"""

from typing import Any

import numpy as np
from numba import njit

from GenADCS.backends.python.dynamics.drag_model.projected_area import (
    projected_area_drag_torque,
)
from GenADCS.backends.python.dynamics.gravity_gradient_model.static import (
    static_gravity_gradient_torque,
)
from GenADCS.backends.python.dynamics.residual_dipole_model.static import (
    static_residual_dipole_torque,
)
from GenADCS.backends.python.dynamics.srp_model.projected_area import (
    AU_M,
    SOLAR_PRESSURE_AT_1_AU_PA,
    projected_area_srp_torque,
)
from GenADCS.backends.python.helpers.math.derivatives import quaternion_derivative
from GenADCS.backends.python.helpers.math.frames.frames import inertial_to_body
from GenADCS.backends.python.helpers.math.matrix_exponential import (
    van_loan_discretize,
    zero_order_hold_noise,
)
from GenADCS.backends.python.helpers.math.rotations.quaternion.algebra import (
    normalize_quaternion,
)
from GenADCS.backends.python.helpers.math.rotations.quaternion.conversions import (
    quaternion_to_dcm,
)
from GenADCS.backends.python.helpers.math.vector import skew

PROPAGATION_MODES = ("dynamics", "constant_rate")
DISTURBANCE_TORQUES = ("gravity_gradient", "residual_dipole", "drag", "srp", "thruster")
GRAVITY_GRADIENT = 1
RESIDUAL_DIPOLE = 2
DRAG = 4
SRP = 8
THRUSTER = 16
ENVIRONMENT_SIZE = 17
MAX_SUBSTEP_ANGLE = 0.1  # rad of rotation per RK4 substep in ``propagate``
MAX_SUBSTEPS = 1000


def _owned(value, dtype=np.float64) -> np.ndarray:
    """A writable C-contiguous copy, so every model tuple has the same Numba type."""
    return np.array(value, dtype=dtype, order="C", copy=True)


def _positive_definite(j: np.ndarray) -> bool:
    if not np.isfinite(j).all():
        return False
    try:
        factor = np.linalg.cholesky(j)
    except np.linalg.LinAlgError:
        return False
    # A singular pivot can round upward. Use the covariance roundoff scale.
    tol = 64 * 3 * np.finfo(np.float64).eps
    return bool(np.all(np.diag(factor) ** 2 > tol * np.diag(j)))


def _validated_inertia(value: np.ndarray) -> np.ndarray:
    """Use the handoff relative Frobenius tolerance, then test the tensor we store."""
    error = "inertia must be a finite symmetric positive definite 3x3 matrix"
    j = _owned(value)
    if j.shape != (3, 3) or not np.isfinite(j).all():
        raise ValueError(error)
    scale = np.max(np.abs(j))
    if scale == 0.0:
        raise ValueError(error)
    scaled = j / scale
    if np.linalg.norm(scaled - scaled.T) > 1e-8 * np.linalg.norm(scaled):
        raise ValueError(error)
    for i in range(3):
        for k in range(i):
            j[i, k] = j[k, i] = 0.5 * j[i, k] + 0.5 * j[k, i]
    if not _positive_definite(j):
        raise ValueError(error)
    return j


def disturbance_flags(names: tuple[str, ...]) -> int:
    """Return the bit mask for validated disturbance-torque names."""
    flags = 0
    for name in names:
        flags |= 1 << DISTURBANCE_TORQUES.index(name)
    return flags


def process_model(
    mode: int,
    flags: int,
    inertia: np.ndarray,
    wheel_axes: np.ndarray,
    wheel_inertias: np.ndarray,
    mtq_axes: np.ndarray,
    control_noise: np.ndarray,
    normals: np.ndarray,
    arms: np.ndarray,
    areas: np.ndarray,
    drag_coefficients: np.ndarray,
    optical_coefficients: np.ndarray,
    dipole: np.ndarray,
    mu: float,
    thruster_torques: np.ndarray | None = None,
) -> tuple:
    """Pack validated numeric inputs into the tuple the kernels read.

    ``mode`` is 1 for dynamics propagation and 0 for constant rate. The
    angular-acceleration solve uses the inertia without the wheel rotors'
    spin-axis terms, matching the truth dynamics.
    """
    inertia = _validated_inertia(inertia)
    wheel_axes = _owned(wheel_axes, dtype=np.float64).reshape((-1, 3))
    wheel_inertias = _owned(wheel_inertias, dtype=np.float64).reshape(-1)
    mtq_axes = _owned(mtq_axes, dtype=np.float64).reshape((-1, 3))
    bus = inertia.copy()
    for i in range(wheel_axes.shape[0]):
        bus -= wheel_inertias[i] * np.outer(wheel_axes[i], wheel_axes[i])
    if mode == 1 and not _positive_definite(bus):
        raise ValueError("estimator inertia excluding wheel rotors must be positive definite")
    noise = _owned(control_noise, dtype=np.float64).reshape(-1)
    return (
        np.array([mode, flags], dtype=np.int64),
        inertia,
        _owned(np.linalg.inv(bus)),
        wheel_axes,
        wheel_inertias,
        mtq_axes,
        _owned(noise * noise),
        _owned(normals, dtype=np.float64).reshape((-1, 3)),
        _owned(arms, dtype=np.float64).reshape((-1, 3)),
        _owned(areas, dtype=np.float64).reshape(-1),
        _owned(drag_coefficients, dtype=np.float64).reshape(-1),
        _owned(optical_coefficients, dtype=np.float64).reshape((-1, 3)),
        _owned(dipole, dtype=np.float64).reshape(3),
        np.array([float(mu)]),
        np.zeros(ENVIRONMENT_SIZE + wheel_axes.shape[0] + 1),
        np.zeros((0, 3)) if thruster_torques is None else _owned(thruster_torques),
    )


def constant_rate_model() -> tuple:
    """Return the placeholder model that keeps the constant-rate predict."""
    empty3 = np.zeros((0, 3))
    empty = np.zeros(0)
    return process_model(
        0, 0, np.eye(3), empty3, empty, empty3, empty, empty3, empty3, empty, empty, empty3,
        np.zeros(3), 1.0,
    )


@njit(cache=True, nogil=True)
def propagation_mode(model) -> int:
    return model[0][0]


@njit(cache=True, nogil=True)
def advance_inputs(model, environment: np.ndarray, commands: np.ndarray, momentum: np.ndarray):
    """Return the inputs for the step ending now and remember the end values.

    The first call (no stored start) uses the current values for both ends,
    which is exact for the zero-length first prediction.
    """
    memory = model[14]
    n_env = ENVIRONMENT_SIZE
    n_w = momentum.size
    if memory[n_env + n_w] == 0.0:
        start = environment.copy()
        start_momentum = momentum.copy()
    else:
        start = memory[:n_env].copy()
        start_momentum = memory[n_env : n_env + n_w].copy()
    memory[:n_env] = environment
    memory[n_env : n_env + n_w] = momentum
    memory[n_env + n_w] = 1.0
    return (commands.copy(), start_momentum, start, environment.copy())


@njit(cache=True, nogil=True)
def interpolate(start: np.ndarray, end: np.ndarray, fraction: float) -> np.ndarray:
    """Environment entries at ``t0 + fraction dt``, linear between the ends."""
    return (1.0 - fraction) * start + fraction * end


@njit(cache=True, nogil=True)
def body_torque(q: np.ndarray, model: Any, inputs: Any, fraction: float) -> np.ndarray:
    """Actuator plus modelled disturbance torque [N m] at ``t0 + fraction dt``."""
    flags = model[0][1]
    inertia = model[1]
    wheel_axes = model[3]
    mtq_axes = model[5]
    commands, _momentum, start, end = inputs
    n_w = wheel_axes.shape[0]
    torque = np.zeros(3)
    for i in range(n_w):
        torque += wheel_axes[i] * commands[i]
    if mtq_axes.shape[0] > 0 or flags & RESIDUAL_DIPOLE:
        field = interpolate(start[6:9], end[6:9], fraction)
        if np.all(np.isfinite(field)):
            if mtq_axes.shape[0] > 0:
                dipole = np.zeros(3)
                for j in range(mtq_axes.shape[0]):
                    dipole += mtq_axes[j] * commands[n_w + j]
                torque += static_residual_dipole_torque(dipole, field, q)
            if flags & RESIDUAL_DIPOLE:
                torque += static_residual_dipole_torque(model[12], field, q)
    if flags & GRAVITY_GRADIENT:
        position = interpolate(start[0:3], end[0:3], fraction)
        torque += static_gravity_gradient_torque(position, q, inertia, model[13][0])
    if flags & DRAG:
        torque += projected_area_drag_torque(
            interpolate(start[3:6], end[3:6], fraction),
            q,
            end[12],
            model[7],
            model[8],
            model[9],
            model[10],
        )
    if flags & SRP:
        torque += projected_area_srp_torque(
            interpolate(start[0:3], end[0:3], fraction),
            end[9:12],
            q,
            model[7],
            model[8],
            model[9],
            model[11],
            end[13],
        )
    if flags & THRUSTER:
        torque += end[14:17]
    return torque


@njit(cache=True, nogil=True)
def body_torque_attitude_jacobian(
    q: np.ndarray, model: Any, inputs: Any, fraction: float
) -> np.ndarray:
    r"""``d body_torque / d dtheta`` (3x3) in the left error ``q_true = Exp(dtheta) q``.

    Every attitude-dependent torque reads inertial vectors rotated into the
    body, and ``d(R(q) v)/d dtheta = -[R(q) v]x``:

    * magnetic, ``m x B_b`` (commanded moment plus residual dipole):
      ``-[m]x [B_b]x``;
    * gravity gradient, ``k r_b x J r_b`` with ``k = 3 mu / r^3``:
      ``k ([r_b]x J - [J r_b]x) (-[r_b]x)``;
    * drag, per panel with ``n . v_b > 0``, the force
      ``-c (n . v_b) v_b`` (``c = rho A C_D / 2``) has
      ``d f / d v_b = -c (v_b n^T + (n . v_b) I)``;
    * SRP, per panel with ``n . s_b > 0``, the force
      ``-P A ((a + d) cos s_b + (2 s cos^2 + 2 d cos / 3) n)`` has
      ``d f / d s_b = -P A ((a + d)(s_b n^T + cos I) + (4 s cos + 2 d / 3) n n^T)``;

    each panel torque is ``arm x f``. Panels switch on and off where
    ``n . v_b`` or ``n . s_b`` crosses zero; the derivative takes the side
    ``body_torque`` evaluates (a panel at exactly zero is off). Thruster
    and wheel torques do not depend on attitude.
    """
    flags = model[0][1]
    inertia = model[1]
    wheel_axes = model[3]
    mtq_axes = model[5]
    commands, _momentum, start, end = inputs
    n_w = wheel_axes.shape[0]
    g = np.zeros((3, 3))
    if mtq_axes.shape[0] > 0 or flags & RESIDUAL_DIPOLE:
        field = interpolate(start[6:9], end[6:9], fraction)
        if np.all(np.isfinite(field)):
            moment = np.zeros(3)
            for j in range(mtq_axes.shape[0]):
                moment += mtq_axes[j] * commands[n_w + j]
            if flags & RESIDUAL_DIPOLE:
                moment += model[12]
            g -= skew(moment) @ skew(inertial_to_body(field, q))
    if flags & GRAVITY_GRADIENT:
        position = interpolate(start[0:3], end[0:3], fraction)
        radius = np.sqrt(np.dot(position, position))
        if radius == 0.0:
            raise ValueError("gravity gradient is undefined at the body's centre")
        radial = inertial_to_body(position / radius, q)
        scale = 3.0 * model[13][0] / radius**3
        g -= scale * (skew(radial) @ inertia - skew(inertia @ radial)) @ skew(radial)
    if flags & DRAG:
        density = end[12]
        velocity = inertial_to_body(interpolate(start[3:6], end[3:6], fraction), q)
        speed = np.sqrt(np.dot(velocity, velocity))
        if speed > 0.0 and density > 0.0:
            rotated = skew(velocity)
            normals, arms, areas, coefficients = model[7], model[8], model[9], model[10]
            for i in range(areas.size):
                along = np.dot(normals[i], velocity)
                if along / speed > 0.0:
                    c = 0.5 * density * areas[i] * coefficients[i]
                    d_force = -c * (np.outer(velocity, normals[i]) + along * np.eye(3))
                    g -= skew(arms[i]) @ d_force @ rotated
    if flags & SRP:
        position = interpolate(start[0:3], end[0:3], fraction)
        delta = end[9:12] - position
        distance = np.sqrt(np.dot(delta, delta))
        if distance == 0.0:
            raise ValueError("spacecraft and Sun positions coincide")
        sun = inertial_to_body(delta / distance, q)
        pressure = SOLAR_PRESSURE_AT_1_AU_PA * (AU_M / distance) ** 2 * end[13]
        rotated = skew(sun)
        normals, arms, areas, optical = model[7], model[8], model[9], model[11]
        for i in range(areas.size):
            normal = normals[i]
            cosine = np.dot(normal, sun)
            if cosine > 0.0:
                specular, diffuse, absorptive = optical[i]
                d_force = (
                    -pressure
                    * areas[i]
                    * (
                        (absorptive + diffuse) * (np.outer(sun, normal) + cosine * np.eye(3))
                        + (4.0 * specular * cosine + (2.0 / 3.0) * diffuse)
                        * np.outer(normal, normal)
                    )
                )
                g -= skew(arms[i]) @ d_force @ rotated
    return g


@njit(cache=True, nogil=True)
def rates(
    q: np.ndarray, w: np.ndarray, h: np.ndarray, model: Any, inputs: Any, fraction: float
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(wdot, hdot)``: Euler's equation with wheels, as the truth.

    ``wdot = J_bus^-1 (tau - w x (J w + sum a_i h_i))`` and
    ``hdot_i = -u_i - J_r,i a_i . wdot``.
    """
    inertia = model[1]
    inverse_bus = model[2]
    wheel_axes = model[3]
    wheel_inertias = model[4]
    commands = inputs[0]
    momentum = inertia @ w
    for i in range(wheel_axes.shape[0]):
        momentum += wheel_axes[i] * h[i]
    wdot = inverse_bus @ (body_torque(q, model, inputs, fraction) - np.cross(w, momentum))
    hdot = np.empty(wheel_axes.shape[0])
    for i in range(wheel_axes.shape[0]):
        hdot[i] = -commands[i] - wheel_inertias[i] * np.dot(wheel_axes[i], wdot)
    return wdot, hdot


@njit(cache=True, nogil=True)
def _rk4_span(q, w, h, model, inputs, dt: float, f0: float, f1: float):
    """One RK4 step over the interval fractions ``[f0, f1]`` of the inputs."""
    fm = 0.5 * (f0 + f1)
    k1_q = quaternion_derivative(q, w)
    k1_w, k1_h = rates(q, w, h, model, inputs, f0)
    q2 = normalize_quaternion(q + 0.5 * dt * k1_q)
    w2 = w + 0.5 * dt * k1_w
    h2 = h + 0.5 * dt * k1_h
    k2_q = quaternion_derivative(q2, w2)
    k2_w, k2_h = rates(q2, w2, h2, model, inputs, fm)
    q3 = normalize_quaternion(q + 0.5 * dt * k2_q)
    w3 = w + 0.5 * dt * k2_w
    h3 = h + 0.5 * dt * k2_h
    k3_q = quaternion_derivative(q3, w3)
    k3_w, k3_h = rates(q3, w3, h3, model, inputs, fm)
    q4 = normalize_quaternion(q + dt * k3_q)
    w4 = w + dt * k3_w
    h4 = h + dt * k3_h
    k4_q = quaternion_derivative(q4, w4)
    k4_w, k4_h = rates(q4, w4, h4, model, inputs, f1)
    q_next = normalize_quaternion(q + (dt / 6.0) * (k1_q + 2.0 * k2_q + 2.0 * k3_q + k4_q))
    w_next = w + (dt / 6.0) * (k1_w + 2.0 * k2_w + 2.0 * k3_w + k4_w)
    h_next = h + (dt / 6.0) * (k1_h + 2.0 * k2_h + 2.0 * k3_h + k4_h)
    return q_next, w_next, h_next


@njit(cache=True, nogil=True)
def rk4_step(q: np.ndarray, w: np.ndarray, h: np.ndarray, model, inputs, dt: float):
    """Normalized component RK4 of ``(q, w, h)`` over ``dt``."""
    return _rk4_span(q, w, h, model, inputs, dt, 0.0, 1.0)


@njit(cache=True, nogil=True)
def substeps(w: np.ndarray, dt: float) -> int:
    """RK4 substeps so that each turns the body by at most ``MAX_SUBSTEP_ANGLE``."""
    angle = np.sqrt(np.dot(w, w)) * dt
    if not np.isfinite(angle):
        return 1
    return int(min(MAX_SUBSTEPS, max(1.0, np.ceil(angle / MAX_SUBSTEP_ANGLE))))


@njit(cache=True, nogil=True)
def propagate(
    q: np.ndarray, w: np.ndarray, model: Any, inputs: Any, dt: float, steps: int = 0
) -> tuple[np.ndarray, np.ndarray]:
    """Mean propagation of ``(q, w)`` from the start-of-step wheel momentum.

    The step is split into equal RK4 substeps of at most
    ``MAX_SUBSTEP_ANGLE`` rad of rotation (or ``steps`` when positive), so
    fast sigma points keep the O((w dt)^5) truncation small.
    """
    n = steps if steps > 0 else substeps(w, dt)
    h = inputs[1].copy()
    q_next, w_next = q.copy(), w.copy()
    for k in range(n):
        q_next, w_next, h = _rk4_span(
            q_next, w_next, h, model, inputs, dt / n, k / n, (k + 1) / n
        )
    return q_next, w_next


@njit(cache=True, nogil=True)
def error_jacobians(
    q: np.ndarray, w: np.ndarray, model: Any, inputs: Any
) -> tuple[np.ndarray, np.ndarray]:
    r"""Continuous left-error Jacobians ``F`` (6x6) and ``B`` (6xm) at step start.

    Error ``[dtheta, dw]`` with ``q_true = Exp(dtheta) q``:
    ``d(dtheta)/dt = -[w]x dtheta - dw``; ``d(dw)/dt`` has the analytic
    gyroscopic block ``J_bus^-1([H]x - [w]x J)`` and the attitude block
    ``J_bus^-1 d(tau)/d(dtheta)`` of :func:`body_torque_attitude_jacobian`. ``B`` holds
    ``d(wdot)/du``: ``J_bus^-1 a_i`` per wheel, ``J_bus^-1 (a_j x B_b)`` per
    magnetorquer.
    """
    inertia = model[1]
    inverse_bus = model[2]
    wheel_axes = model[3]
    mtq_axes = model[5]
    h = inputs[1]
    n_w = wheel_axes.shape[0]
    n_m = mtq_axes.shape[0]
    f = np.zeros((6, 6))
    f[:3, :3] = -skew(w)
    f[:3, 3:] = -np.eye(3)
    momentum = inertia @ w
    for i in range(n_w):
        momentum += wheel_axes[i] * h[i]
    f[3:, 3:] = inverse_bus @ (skew(momentum) - skew(w) @ inertia)
    # With only body-fixed wheel torques, the attitude derivative is zero.
    if model[0][1] != 0 or n_m > 0:
        f[3:, :3] = inverse_bus @ body_torque_attitude_jacobian(q, model, inputs, 0.0)
    b = np.zeros((6, n_w + n_m))
    for i in range(n_w):
        b[3:, i] = inverse_bus @ wheel_axes[i]
    if n_m > 0:
        start = inputs[2]
        field = start[6:9]
        if np.all(np.isfinite(field)):
            field_b = quaternion_to_dcm(q) @ field
            for j in range(n_m):
                b[3:, n_w + j] = inverse_bus @ np.cross(mtq_axes[j], field_b)
    return f, b


@njit(cache=True, nogil=True)
def discrete_noise(
    q: np.ndarray,
    w: np.ndarray,
    acceleration_psd: np.ndarray,
    model: Any,
    inputs: Any,
    dt: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(Phi, Qd)`` for the 6-state left error over ``dt``.

    ``Qc = blkdiag(0, acceleration_psd)`` is discretized with Van Loan, then the
    held actuator-noise term ``Gamma Q_u Gamma^T`` is added when actuator
    variances are supplied.
    """
    f, b = error_jacobians(q, w, model, inputs)
    qc = np.zeros((6, 6))
    qc[3:, 3:] = acceleration_psd
    phi, qd = van_loan_discretize(f, qc, dt)
    variance = model[6]
    if variance.size > 0:
        qd = qd + zero_order_hold_noise(f, b, np.diag(variance), dt)
    return phi, qd
