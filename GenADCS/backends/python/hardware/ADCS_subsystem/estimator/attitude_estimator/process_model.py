"""Estimator-side rigid-body process model for the attitude filters.

The plain and augmented attitude filters propagate their
mean by default using nominal inertia, the commanded
wheel torques and magnetorquer dipoles held over the step, the selected
wheel momentum (measured speed times modeled rotor inertia or explicit
ideal momentum), and the configured disturbance torques.
The linearised filters (EKF, MEKF, augmented MEKF) propagate covariance with
the exact derivative of the RK4 step the mean takes (:func:`propagate_sensitivity`):
the transition, the held-command columns and the augmented-parameter columns.
The angular-acceleration noise is the Van Loan discretization of the continuous
error-state Jacobian at the prior mean (analytic in every block, including the
attitude derivative of the disturbance torques), and the held actuator noise
enters through the exact command columns. The UKFs propagate sigma points over
the state and add the same two terms (:func:`discrete_noise`): the Van Loan
noise and the held actuator noise through the exact command columns of the
prior mean's step
(Markley and Crassidis 2014, doi:10.1007/978-1-4939-0802-8; Van Loan 1978,
doi:10.1109/TAC.1978.1101743).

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
from GenADCS.backends.python.helpers.math.derivatives import (
    quaternion_derivative,
    quaternion_normalization_jacobian,
    quaternion_rate_matrix,
)
from GenADCS.backends.python.helpers.math.frames.frames import inertial_to_body
from GenADCS.backends.python.helpers.math.matrix_exponential import van_loan_discretize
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
def advance_inputs(
    model: tuple[np.ndarray, ...],
    environment: np.ndarray,
    commands: np.ndarray,
    momentum: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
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
def carry_momentum(
    model: tuple[np.ndarray, ...], inputs: Any, dt: float, rate_change: np.ndarray
) -> None:
    """Start the next step from the wheel momentum predicted at the end of this one.

    Use it where a step ends without a new wheel reading. The model's
    ``hdot_i = -u_i - J_r,i a_i . wdot`` integrates exactly to
    ``h_i - u_i dt - J_r,i a_i . (w_end - w_start)``.
    """
    memory = model[14]
    for i in range(inputs[1].size):
        memory[ENVIRONMENT_SIZE + i] = (
            inputs[1][i] - inputs[0][i] * dt - model[4][i] * np.dot(model[3][i], rate_change)
        )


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
def quaternion_error_basis(q: np.ndarray) -> np.ndarray:
    r"""``G(q)`` (4x3) with ``Exp(dtheta) q = q + G(q) dtheta`` to first order.

    ``G = 0.5 [-q_v^T; q_0 I - [q_v]x]``. For a unit ``q``,
    ``4 G^T G = I`` and ``dtheta = 4 G(q)^T dq`` for a change ``dq``
    tangent to the unit sphere.
    """
    g = np.empty((4, 3))
    g[0] = -0.5 * q[1:4]
    g[1:4] = 0.5 * (q[0] * np.eye(3) - skew(q[1:4]))
    return g


@njit(cache=True, nogil=True)
def quaternion_derivative_jacobian(w: np.ndarray) -> np.ndarray:
    """``d quaternion_derivative(q, w) / dq`` (4x4), linear in ``w``."""
    a = np.zeros((4, 4))
    a[0, 1:4] = 0.5 * w
    a[1:4, 0] = -0.5 * w
    a[1:4, 1:4] = -0.5 * skew(w)
    return a


@njit(cache=True, nogil=True)
def inertia_basis(k: int) -> np.ndarray:
    """``d J / d j6[k]`` for ``j6 = [Jxx, Jyy, Jzz, Jxy, Jxz, Jyz]``."""
    pairs = ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2))
    basis = np.zeros((3, 3))
    i, j = pairs[k]
    basis[i, j] = 1.0
    basis[j, i] = 1.0
    return basis


@njit(cache=True, nogil=True)
def parameter_rate_jacobian(
    q: np.ndarray,
    w: np.ndarray,
    wdot: np.ndarray,
    model: Any,
    inputs: Any,
    fraction: float,
    meta: np.ndarray,
    count: int,
) -> np.ndarray:
    r"""``d wdot / d p`` (3 x ``count``) at ``t0 + fraction dt``.

    ``model`` and ``inputs`` already hold the parameters (see
    ``augmented_process.at_parameters``) and ``wdot`` is the acceleration
    there. With ``wdot = M (tau - w x (J w + sum a_i h_i))``, ``M`` the inverse
    of the bus inertia ``J - sum J_i a_i a_i^T`` (rebuilt from the estimated
    ``J``, so ``dM^-1/dp_k = E_k``), and ``E_k = dJ/dp_k``:

    * inertia: ``M (-E_k wdot - w x E_k w + k r_b x E_k r_b)``, the last
      term only with gravity gradient (``k = 3 mu / r^3``);
    * residual dipole: ``-M [B_b]x``, when the field is defined;
    * external torque: ``M``;
    * sensor biases: zero.
    """
    inverse = model[2]
    start, end = inputs[2], inputs[3]
    columns = np.zeros((3, count))
    if meta[1]:
        gravity = model[0][1] & GRAVITY_GRADIENT
        radial = np.zeros(3)
        scale = 0.0
        if gravity:
            position = interpolate(start[0:3], end[0:3], fraction)
            radius = np.sqrt(np.dot(position, position))
            if radius == 0.0:
                raise ValueError("gravity gradient is undefined at the body's centre")
            radial = inertial_to_body(position / radius, q)
            scale = 3.0 * model[13][0] / radius**3
        for k in range(6):
            basis = inertia_basis(k)
            term = -(basis @ wdot) - np.cross(w, basis @ w)
            if gravity:
                term += scale * np.cross(radial, basis @ radial)
            columns[:, meta[2] + k] = inverse @ term
    if meta[3]:
        field = interpolate(start[6:9], end[6:9], fraction)
        if np.all(np.isfinite(field)):
            columns[:, meta[4] : meta[4] + 3] = -(inverse @ skew(inertial_to_body(field, q)))
    if meta[5]:
        columns[:, meta[6] : meta[6] + 3] = inverse
    return columns


@njit(cache=True, nogil=True)
def _stage_jacobians(
    q: np.ndarray,
    w: np.ndarray,
    h: np.ndarray,
    wdot: np.ndarray,
    model: Any,
    inputs: Any,
    fraction: float,
    meta: np.ndarray,
    n_seed: int,
    count: int,
) -> tuple[np.ndarray, np.ndarray]:
    r"""``(A, B)`` of the rates ``[qdot, wdot, hdot]`` at one RK4 stage.

    ``A`` is ``d rates / d [q, w, h]`` in the raw components; the attitude
    columns hold ``J_bus^-1 d(tau)/d(dtheta) 4 G(q)^T``, exact along the
    unit sphere, which is where every stage quaternion moves. ``B`` holds
    the explicit derivatives with respect to the columns
    ``[n_seed directions, commands, parameters]``: zero, ``d rates / du``
    (wheel ``J_bus^-1 a_i`` and ``hdot_i = -u_i - ...``, magnetorquer
    ``J_bus^-1 (a_j x B_b)`` with the field of this stage) and
    :func:`parameter_rate_jacobian`. The wheel momentum rows follow from
    ``hdot_i = -u_i - J_r,i a_i . wdot``.
    """
    inertia = model[1]
    inverse = model[2]
    axes = model[3]
    rotor = model[4]
    mtq = model[5]
    n_w = axes.shape[0]
    n_m = mtq.shape[0]
    nz = 7 + n_w
    a = np.zeros((nz, nz))
    b = np.zeros((nz, n_seed + n_w + n_m + count))
    a[0:4, 0:4] = quaternion_derivative_jacobian(w)
    a[0:4, 4:7] = quaternion_rate_matrix(q)
    momentum = inertia @ w
    for i in range(n_w):
        momentum += axes[i] * h[i]
    a[4:7, 4:7] = inverse @ (skew(momentum) - skew(w) @ inertia)
    for i in range(n_w):
        a[4:7, 7 + i] = -(inverse @ np.cross(w, axes[i]))
        b[4:7, n_seed + i] = inverse @ axes[i]
    # With only body-fixed wheel torques, the attitude derivative is zero.
    if model[0][1] != 0 or n_m > 0:
        a[4:7, 0:4] = (
            inverse
            @ body_torque_attitude_jacobian(q, model, inputs, fraction)
            @ (4.0 * quaternion_error_basis(q).T)
        )
    if n_m > 0:
        field = interpolate(inputs[2][6:9], inputs[3][6:9], fraction)
        if np.all(np.isfinite(field)):
            field_b = inertial_to_body(field, q)
            for j in range(n_m):
                b[4:7, n_seed + n_w + j] = inverse @ np.cross(mtq[j], field_b)
    if count > 0:
        b[4:7, n_seed + n_w + n_m :] = parameter_rate_jacobian(
            q, w, wdot, model, inputs, fraction, meta, count
        )
    for i in range(n_w):
        a[7 + i] = -rotor[i] * (axes[i] @ a[4:7])
        b[7 + i] = -rotor[i] * (axes[i] @ b[4:7])
        b[7 + i, n_seed + i] -= 1.0
    return a, b


@njit(cache=True, nogil=True)
def _rk4_span_sensitivity(
    q: np.ndarray,
    w: np.ndarray,
    h: np.ndarray,
    t: np.ndarray,
    model: Any,
    inputs: Any,
    dt: float,
    f0: float,
    f1: float,
    meta: np.ndarray,
    n_seed: int,
    count: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """:func:`_rk4_span` and the forward sensitivity ``t`` of ``[q, w, h]``.

    Every stage state is differentiated as it is computed: ``d_i = A_i t_i +
    B_i`` for the rates, ``t + c dt d_i`` for the next stage, and the
    normalisation Jacobian on the quaternion rows wherever the quaternion
    is renormalised.
    """
    fm = 0.5 * (f0 + f1)
    k1_q = quaternion_derivative(q, w)
    k1_w, k1_h = rates(q, w, h, model, inputs, f0)
    a, b = _stage_jacobians(q, w, h, k1_w, model, inputs, f0, meta, n_seed, count)
    d1 = a @ t + b
    v2 = q + 0.5 * dt * k1_q
    q2 = normalize_quaternion(v2)
    w2 = w + 0.5 * dt * k1_w
    h2 = h + 0.5 * dt * k1_h
    t2 = t + 0.5 * dt * d1
    t2[:4] = quaternion_normalization_jacobian(v2) @ t2[:4]
    k2_q = quaternion_derivative(q2, w2)
    k2_w, k2_h = rates(q2, w2, h2, model, inputs, fm)
    a, b = _stage_jacobians(q2, w2, h2, k2_w, model, inputs, fm, meta, n_seed, count)
    d2 = a @ t2 + b
    v3 = q + 0.5 * dt * k2_q
    q3 = normalize_quaternion(v3)
    w3 = w + 0.5 * dt * k2_w
    h3 = h + 0.5 * dt * k2_h
    t3 = t + 0.5 * dt * d2
    t3[:4] = quaternion_normalization_jacobian(v3) @ t3[:4]
    k3_q = quaternion_derivative(q3, w3)
    k3_w, k3_h = rates(q3, w3, h3, model, inputs, fm)
    a, b = _stage_jacobians(q3, w3, h3, k3_w, model, inputs, fm, meta, n_seed, count)
    d3 = a @ t3 + b
    v4 = q + dt * k3_q
    q4 = normalize_quaternion(v4)
    w4 = w + dt * k3_w
    h4 = h + dt * k3_h
    t4 = t + dt * d3
    t4[:4] = quaternion_normalization_jacobian(v4) @ t4[:4]
    k4_q = quaternion_derivative(q4, w4)
    k4_w, k4_h = rates(q4, w4, h4, model, inputs, f1)
    a, b = _stage_jacobians(q4, w4, h4, k4_w, model, inputs, f1, meta, n_seed, count)
    d4 = a @ t4 + b
    v_next = q + (dt / 6.0) * (k1_q + 2.0 * k2_q + 2.0 * k3_q + k4_q)
    q_next = normalize_quaternion(v_next)
    w_next = w + (dt / 6.0) * (k1_w + 2.0 * k2_w + 2.0 * k3_w + k4_w)
    h_next = h + (dt / 6.0) * (k1_h + 2.0 * k2_h + 2.0 * k3_h + k4_h)
    t_next = t + (dt / 6.0) * (d1 + 2.0 * d2 + 2.0 * d3 + d4)
    t_next[:4] = quaternion_normalization_jacobian(v_next) @ t_next[:4]
    return q_next, w_next, h_next, t_next


@njit(cache=True, nogil=True)
def propagate_sensitivity(
    q: np.ndarray,
    w: np.ndarray,
    seed: np.ndarray,
    model: Any,
    inputs: Any,
    dt: float,
    steps: int,
    meta: np.ndarray,
    count: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    r""":func:`propagate` and the exact derivative of its result.

    Returns ``(q+, w+, S)`` with ``S = d[q+, w+] / d[s, u, p]`` (7 x c): the
    columns are the ``seed`` directions of the raw ``[q, w]`` (7 x s), then
    the held commands (wheels, then magnetorquers), then the ``count``
    augmented parameters of ``meta`` (``augmented_process`` layout;
    ``count = 0`` for none). The derivative follows every RK4 stage of every
    substep (the count chosen from ``w`` unless ``steps`` is positive), with
    the stage fractions of the interpolated inputs, the renormalisation of
    each stage quaternion and the internal wheel momentum ``h``, which is
    not a filter state but feeds ``wdot``. The mean is bit-for-bit
    :func:`propagate`.
    """
    n = steps if steps > 0 else substeps(w, dt)
    n_w = model[3].shape[0]
    n_u = n_w + model[5].shape[0]
    n_seed = seed.shape[1]
    t = np.zeros((7 + n_w, n_seed + n_u + count))
    t[:7, :n_seed] = seed
    h = inputs[1].copy()
    q_next, w_next = q.copy(), w.copy()
    for k in range(n):
        q_next, w_next, h, t = _rk4_span_sensitivity(
            q_next, w_next, h, t, model, inputs, dt / n, k / n, (k + 1) / n, meta, n_seed, count
        )
    return q_next, w_next, np.ascontiguousarray(t[:7])


@njit(cache=True, nogil=True)
def _error_dynamics(q: np.ndarray, w: np.ndarray, model: Any, inputs: Any) -> np.ndarray:
    """State block F. Diffusion does not need the actuator columns B."""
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
    return f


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
    f = _error_dynamics(q, w, model, inputs)
    inverse_bus = model[2]
    wheel_axes = model[3]
    mtq_axes = model[5]
    n_w = wheel_axes.shape[0]
    n_m = mtq_axes.shape[0]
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
def acceleration_noise(
    q: np.ndarray,
    w: np.ndarray,
    acceleration_psd: np.ndarray,
    model: Any,
    inputs: Any,
    dt: float,
) -> np.ndarray:
    """Van Loan ``Qd`` (6x6) of ``Qc = blkdiag(0, acceleration_psd)`` over ``dt``.

    The kernel ``exp(F s)`` uses the continuous left-error Jacobian at the
    prior mean (:func:`error_jacobians`).
    """
    f = _error_dynamics(q, w, model, inputs)
    # The integral of Phi Qc Phi.T vanishes for zero diffusion. Keep the
    # ordinary validation path for invalid time or non-finite dynamics.
    if dt >= 0.0 and np.isfinite(dt) and np.all(acceleration_psd == 0.0) and np.all(np.isfinite(f)):
        return np.zeros((6, 6))
    qc = np.zeros((6, 6))
    qc[3:, 3:] = acceleration_psd
    return van_loan_discretize(f, qc, dt)[1]


@njit(cache=True, nogil=True)
def held_command_noise(gamma: np.ndarray, model: Any) -> np.ndarray:
    """``Gamma diag(control variance) Gamma^T``: command noise held over the step.

    ``gamma`` holds the derivative of the propagated state with respect to
    each command (one column per wheel, then per magnetorquer).
    """
    variance = model[6]
    noise = np.zeros((gamma.shape[0], gamma.shape[0]))
    for k in range(variance.size):
        noise += variance[k] * np.outer(gamma[:, k], gamma[:, k])
    return 0.5 * (noise + noise.T)


@njit(cache=True, nogil=True)
def error_transition(
    q: np.ndarray,
    w: np.ndarray,
    model: Any,
    inputs: Any,
    dt: float,
    meta: np.ndarray,
    count: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    r"""``(q+, w+, Phi, Gamma, P)`` of :func:`propagate` in the left error.

    The error is ``[dtheta, dw]`` with ``q_true = Exp(dtheta) q``. A change
    ``dtheta`` moves the raw quaternion by ``G(q) dtheta``
    (:func:`quaternion_error_basis`); at the end, ``dtheta+ = 4 G(q+)^T dq+``.
    ``Phi`` (6x6) is the exact derivative of the RK4 step with the substep
    count chosen from ``w``, ``Gamma`` (6 x commands) that with respect to
    the held commands, and ``P`` (6 x ``count``) that with respect to the
    augmented parameters of ``meta`` (zero for sensor biases). The mean is
    bit-for-bit :func:`propagate`.
    """
    seed = np.zeros((7, 6))
    seed[:4, :3] = quaternion_error_basis(q)
    seed[4:, 3:] = np.eye(3)
    q_next, w_next, sensitivity = propagate_sensitivity(
        q, w, seed, model, inputs, dt, 0, meta, count
    )
    full = np.empty((6, sensitivity.shape[1]))
    full[:3] = 4.0 * quaternion_error_basis(q_next).T @ sensitivity[:4]
    full[3:] = sensitivity[4:]
    n_u = model[3].shape[0] + model[5].shape[0]
    return (
        q_next,
        w_next,
        np.ascontiguousarray(full[:, :6]),
        np.ascontiguousarray(full[:, 6 : 6 + n_u]),
        np.ascontiguousarray(full[:, 6 + n_u :]),
    )


@njit(cache=True, nogil=True)
def discrete_noise(
    q: np.ndarray,
    w: np.ndarray,
    acceleration_psd: np.ndarray,
    model: Any,
    inputs: Any,
    dt: float,
) -> np.ndarray:
    r"""``Qd`` (6x6) of the sigma-point filters, whose points cover the state only.

    :func:`acceleration_noise` plus the held actuator-noise term
    ``Gamma Q_u Gamma^T`` (:func:`held_command_noise`). ``Gamma`` is the exact
    derivative of the RK4 step with respect to the held commands, at the
    prior mean and with its substep count (:func:`error_transition`), as in
    the EKF and the MEKFs; the central sigma point takes that step. Without
    actuator noise the chain is not evaluated.
    """
    qd = acceleration_noise(q, w, acceleration_psd, model, inputs, dt)
    if np.any(model[6] > 0.0):
        gamma = error_transition(q, w, model, inputs, dt, np.zeros(8, dtype=np.int64), 0)[3]
        qd = qd + held_command_noise(gamma, model)
    return qd
