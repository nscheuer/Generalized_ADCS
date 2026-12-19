"""Process-model propagation of the plain filters against closed forms.

Expected values are analytic: constant rate for a spherical body, the
axisymmetric nutation frequency, a fixed-axis rotation under a constant
torque parallel to the rate, conservation of inertial angular momentum under
internal wheel torques, and high-precision numerical derivatives
(Richardson-extrapolated central differences) of the RK4 step and of the
angular acceleration.
"""

from importlib import import_module
from typing import Any

import numpy as np
import pytest

from GenADCS.backends.python.hardware.ADCS_subsystem.estimator import (
    AttitudeBatchedUKF,
    AttitudeEKF,
    AttitudeMEKF,
    AttitudeSequentialSRUKF,
    AttitudeSequentialUKF,
)
from GenADCS.backends.python.hardware.ADCS_subsystem.estimator.attitude_estimator import (
    attitude_ekf,
    attitude_mekf,
    attitude_sequential_srukf,
    attitude_sequential_ukf,
)
from GenADCS.backends.python.hardware.ADCS_subsystem.estimator.attitude_estimator.process_model import (
    ENVIRONMENT_SIZE,
    GRAVITY_GRADIENT,
    RESIDUAL_DIPOLE,
    THRUSTER,
    advance_inputs,
    body_torque,
    error_jacobians,
    error_transition,
    process_model,
    propagate,
    rk4_step,
)
from GenADCS.tests.conformance._numerical_jacobian import (
    jacobian,
    left_attitude_jacobian,
    quaternion_exp,
    quaternion_multiply,
    relative_error,
)

EMPTY3 = np.zeros((0, 3))
EMPTY = np.zeros(0)
_PROCESS: Any = import_module(
    "GenADCS.backends.python.hardware.ADCS_subsystem.estimator.attitude_estimator.process_model"
)


def _model(inertia, flags=THRUSTER):
    return process_model(
        1, flags, inertia, EMPTY3, EMPTY, EMPTY3, EMPTY, EMPTY3, EMPTY3, EMPTY, EMPTY, EMPTY3,
        np.zeros(3), 3.986004418e14,
    )


def test_process_inertia_is_symmetric_before_validation_and_use():
    j = 10.0 * np.eye(3)
    j[0, 1] = 1e-7
    expected = 10.0 * np.eye(3)
    expected[0, 1] = expected[1, 0] = 5e-8
    np.testing.assert_array_equal(_model(j)[1], expected)
    # The lower triangle alone would give a positive definite matrix.
    j[0, 1], j[1, 0] = 10.0 + 2e-8, 10.0 - 1e-8
    with pytest.raises(ValueError, match="inertia"):
        _model(j)


def _inputs(torque):
    env = np.zeros(ENVIRONMENT_SIZE)
    env[0] = 7.0e6
    env[6:9] = np.nan
    env[14:17] = torque
    return (EMPTY.copy(), EMPTY.copy(), env, env.copy())


def _multiply(a, b):
    return np.array(
        [
            a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3],
            a[0] * b[1] + a[1] * b[0] + a[2] * b[3] - a[3] * b[2],
            a[0] * b[2] - a[1] * b[3] + a[2] * b[0] + a[3] * b[1],
            a[0] * b[3] + a[1] * b[2] - a[2] * b[1] + a[3] * b[0],
        ]
    )


def _rotated(q0, axis, theta):
    """Closed form for a fixed body axis: q(t) = Exp(-theta n) q0."""
    s = np.sin(0.5 * theta)
    return _multiply(np.array([np.cos(0.5 * theta), *(-s * np.asarray(axis))]), q0)


def _assert_quat(actual, expected, tol):
    sign = -1.0 if np.dot(actual, expected) < 0 else 1.0
    np.testing.assert_allclose(actual, sign * expected, rtol=0, atol=tol)


def _body_from_inertial(q):
    w, x, y, z = q
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ]
    )


def test_spherical_torque_free_mean_keeps_constant_rate():
    q0 = np.array([0.9, 0.1, -0.3, 0.2])
    q0 /= np.linalg.norm(q0)
    w0 = np.array([0.02, -0.01, 0.03])
    model, inputs = _model(2.0 * np.eye(3)), _inputs(np.zeros(3))
    q, w = q0, w0
    for _ in range(200):
        q, w = propagate(q, w, model, inputs, 0.5)
    # Normalized RK4 carries an O((w dt)^5) attitude error per step.
    _assert_quat(q, _rotated(q0, w0 / np.linalg.norm(w0), np.linalg.norm(w0) * 100.0), 1e-8)
    np.testing.assert_allclose(w, w0, rtol=0, atol=1e-15)


def test_fast_rotation_is_split_into_substeps():
    # 2.5 rad in one 5 s prediction: a single RK4 step is off by ~1e-3 rad,
    # 25 substeps of 0.1 rad keep the closed form to ~1e-7.
    q0, w0 = np.array([1.0, 0.0, 0.0, 0.0]), np.array([0.0, 0.3, 0.4])
    q, w = propagate(q0, w0, _model(np.eye(3)), _inputs(np.zeros(3)), 5.0)
    _assert_quat(q, _rotated(q0, w0 / 0.5, 2.5), 1e-6)


def test_axisymmetric_torque_free_rate_nutates_at_the_closed_form_frequency():
    # Euler: w1' = -lambda w2, w2' = lambda w1, lambda = (I3 - It) / It w3.
    it, i3 = 0.10, 0.05
    w0 = np.array([0.03, -0.01, 0.04])
    lam = (i3 - it) / it * w0[2]
    inertia = np.diag([it, it, i3])
    model, inputs = _model(inertia), _inputs(np.zeros(3))
    q, w = np.array([1.0, 0.0, 0.0, 0.0]), w0
    h0 = _body_from_inertial(q).T @ (inertia @ w0)
    for _ in range(800):
        q, w = propagate(q, w, model, inputs, 0.25)
    t = 200.0
    expected = [
        w0[0] * np.cos(lam * t) - w0[1] * np.sin(lam * t),
        w0[0] * np.sin(lam * t) + w0[1] * np.cos(lam * t),
        w0[2],
    ]
    np.testing.assert_allclose(w, expected, rtol=0, atol=1e-9)
    np.testing.assert_allclose(_body_from_inertial(q).T @ (inertia @ w), h0, rtol=0, atol=1e-10)


def test_constant_torque_along_the_rate_follows_the_closed_form():
    inertia, w0n, taun = 0.4, 0.01, 2e-4
    axis = np.array([0.6, 0.0, 0.8])
    model, inputs = _model(inertia * np.eye(3)), _inputs(axis * taun)
    q0 = np.array([0.8, 0.0, 0.6, 0.0])
    q, w = q0, axis * w0n
    for _ in range(60):
        q, w = propagate(q, w, model, inputs, 1.0)
    t = 60.0
    np.testing.assert_allclose(w, axis * (w0n + taun * t / inertia), rtol=0, atol=1e-14)
    _assert_quat(q, _rotated(q0, axis, w0n * t + taun * t * t / (2 * inertia)), 1e-8)


def test_internal_wheel_torque_conserves_total_inertial_momentum():
    inertia = np.array([[0.12, 0.01, 0.0], [0.01, 0.10, -0.004], [0.0, -0.004, 0.06]])
    model = process_model(
        1, 0, inertia, np.eye(3), np.array([2e-4, 2e-4, 3e-4]), EMPTY3, np.zeros(3),
        EMPTY3, EMPTY3, EMPTY, EMPTY, EMPTY3, np.zeros(3), 3.986004418e14,
    )
    env = np.zeros(ENVIRONMENT_SIZE)
    env[6:9] = np.nan
    q, w = np.array([1.0, 0.0, 0.0, 0.0]), np.array([0.01, -0.02, 0.015])
    h = np.array([0.002, -0.001, 0.0005])
    commands = np.array([1e-5, -2e-5, 5e-6])
    total0 = _body_from_inertial(q).T @ (inertia @ w + h)
    for _ in range(400):
        q, w, h = rk4_step(q, w, h, model, (commands, h, env, env), 0.25)
    # Bound: RK4 truncation, about (|w| dt)^5 |H| per step.
    np.testing.assert_allclose(
        _body_from_inertial(q).T @ (inertia @ w + h), total0, rtol=0, atol=1e-10
    )
    assert abs(h[0] - (0.002 - 1e-5 * 100.0)) < 5e-4


def _numerical_transition(
    q: np.ndarray, w: np.ndarray, model: Any, inputs: Any, dt: float
) -> np.ndarray:
    """Phi as the numerical derivative of the propagated mean in the left errors."""
    q1, w1 = _PROCESS.propagate(q, w, model, inputs, dt)
    conjugate = q1 * np.array([1.0, -1.0, -1.0, -1.0])

    def error(x: np.ndarray) -> np.ndarray:
        qp, wp = _PROCESS.propagate(
            quaternion_multiply(quaternion_exp(x[:3]), q), w + x[3:], model, inputs, dt
        )
        rel = quaternion_multiply(qp, conjugate)
        rel = -rel if rel[0] < 0 else rel
        vn = np.linalg.norm(rel[1:])
        scale = 2 * np.arctan2(vn, rel[0]) / vn if vn > 0 else 2.0
        return np.concatenate([scale * rel[1:], wp - w1])

    return jacobian(error, np.zeros(6))


def test_error_transition_matches_the_derivative_of_the_rk4_step():
    """The filters' Phi is the exact derivative of the RK4 mean.

    Issue #882, part 4: Phi is chained through the RK4 stages, so it
    matches the reference to its accuracy, about 1e-12 here. Van Loan's
    exp(F dt) with F frozen at the step start differed by 3.6e-7.
    """
    model = _model(np.diag([0.12, 0.09, 0.05]))
    inputs = _inputs(np.array([1e-5, -2e-5, 3e-5]))
    q = np.array([0.9, 0.3, -0.2, 0.1])
    q /= np.linalg.norm(q)
    w = np.array([0.04, -0.03, 0.05])
    phi = error_transition(q, w, model, inputs, 0.02, np.zeros(8, dtype=np.int64), 0)[2]
    expected = _numerical_transition(q, w, model, inputs, 0.02)
    np.testing.assert_allclose(phi, expected, rtol=0, atol=1e-10)


def test_gravity_gradient_requires_a_nonzero_sampled_position():
    inertia = np.diag([1.0, 2.0, 3.0])
    inputs = _inputs(np.zeros(3))
    start, end = inputs[2:]

    def predict(model, rate=0.0):
        return attitude_mekf.predict_dynamics(
            np.array([1.0, 0.0, 0.0, 0.0]),
            np.array([rate, 0.0, 0.0]),
            1e-3 * np.eye(6),
            np.zeros((3, 3)),
            1.0,
            model,
            inputs,
        )

    start[0] = end[0] = 0.0
    # With no gravity-gradient term, the position slots are unused.
    assert np.isfinite(predict(_model(inertia))[2]).all()
    model = _model(inertia, GRAVITY_GRADIENT)
    for x0, x1 in [(0.0, 0.0), (7e6, 0.0), (7e6, -7e6)]:
        start[0], end[0] = x0, x1
        with pytest.raises(ValueError, match="gravity gradient is undefined at the body's centre"):
            predict(model)
    # A single RK4 step samples 0, 1/2 and 1, never the crossing at 1/4.
    end[0] = -21e6
    assert np.isfinite(predict(model)[2]).all()
    # At 0.15 rad/s the prediction uses two substeps and now samples 1/4.
    with pytest.raises(ValueError, match="gravity gradient is undefined at the body's centre"):
        predict(model, rate=0.15)


def test_zero_rate_spherical_dynamics_matches_the_constant_rate_predict():
    # With w = 0 and no torque both models have F = [[0, -I], [0, 0]].
    model, inputs = _model(np.eye(3)), _inputs(np.zeros(3))
    q, p = np.array([1.0, 0.0, 0.0, 0.0]), np.eye(6) * 1e-3
    psd = np.diag([2e-6, 3e-6, 4e-6])
    a = attitude_mekf.predict(q, np.zeros(3), p, psd, 3.0)
    b = attitude_mekf.predict_dynamics(q, np.zeros(3), p, psd, 3.0, model, inputs)
    np.testing.assert_allclose(a[2], b[2], rtol=0, atol=1e-17)


@pytest.mark.parametrize(
    "predict, size",
    [
        (attitude_mekf.predict_dynamics, 6),
        (attitude_ekf.predict_dynamics, 7),
        (attitude_sequential_ukf.predict_dynamics, 6),
        (attitude_sequential_srukf.predict_dynamics, 6),
    ],
)
def test_dynamics_predictors_reject_invalid_steps(predict, size):
    model, inputs = _model(np.eye(3)), _inputs(np.zeros(3))
    q = np.array([1.0, 0.0, 0.0, 0.0])
    for dt in (np.nan, np.inf, -np.inf, -0.1):
        with pytest.raises(ValueError, match="dt"):
            predict(q, np.zeros(3), np.eye(size), np.zeros((3, 3)), dt, model, inputs)


def test_every_plain_filter_mean_follows_the_constant_torque_closed_form():
    inertia, w0n, taun, dt = 0.4, 0.01, 2e-4, 2.0
    axis = np.array([0.0, 0.6, 0.8])
    model, inputs = _model(inertia * np.eye(3)), _inputs(axis * taun)
    q0, w0 = np.array([1.0, 0.0, 0.0, 0.0]), axis * w0n
    psd = np.eye(3) * 1e-12
    expected_q = _rotated(q0, axis, w0n * dt + taun * dt * dt / (2 * inertia))
    expected_w = axis * (w0n + taun * dt / inertia)
    results = [
        (attitude_mekf.predict_dynamics(q0, w0, np.eye(6) * 1e-10, psd, dt, model, inputs), 1e-14),
        (attitude_ekf.predict_dynamics(q0, w0, np.eye(7) * 1e-10, psd, dt, model, inputs), 1e-14),
        (attitude_sequential_ukf.predict_dynamics(q0, w0, np.eye(6) * 1e-10, psd, dt, model, inputs), 1e-10),
        (attitude_sequential_srukf.predict_dynamics(q0, w0, np.eye(6) * 1e-10, psd, dt, model, inputs), 1e-10),
    ]
    # RK4 is exact for the rate (constant wdot); the attitude carries the
    # O((w dt)^5) RK4 truncation error.
    for (q, w, _), tol in results:
        _assert_quat(q, expected_q, 1e-8)
        np.testing.assert_allclose(w, expected_w, rtol=0, atol=tol)


def test_advance_inputs_holds_the_previous_tick():
    model = _model(np.eye(3))
    first = np.arange(ENVIRONMENT_SIZE, dtype=float)
    second = first + 100.0
    a = advance_inputs(model, first, EMPTY, EMPTY)
    np.testing.assert_array_equal(a[2], first)
    np.testing.assert_array_equal(a[3], first)
    b = advance_inputs(model, second, EMPTY, EMPTY)
    np.testing.assert_array_equal(b[2], first)
    np.testing.assert_array_equal(b[3], second)


def test_constant_rate_step_without_a_model_is_the_previous_step():
    q = np.array([0.9, 0.1, -0.3, 0.2])
    q /= np.linalg.norm(q)
    w, p, psd = np.array([0.02, -0.01, 0.03]), np.eye(6) * 1e-4, np.diag([1e-8, 2e-8, 3e-8])
    a = attitude_mekf.predict(q, w, p, psd, 1.5)
    b = attitude_mekf.step(q, w, p, psd, 1.5, np.zeros(0), _empty_config())
    for x, y in zip(a, b):
        np.testing.assert_array_equal(x, y)
    a = attitude_sequential_ukf.predict(q, w, p, psd, 1.5)
    b = attitude_sequential_ukf.step(q, w, p, psd, 1.5, np.zeros(0), _empty_config())
    for x, y in zip(a, b):
        np.testing.assert_array_equal(x, y)


def _empty_config():
    from GenADCS.backends.python.environment import Environment
    from GenADCS.backends.python.hardware.ADCS_subsystem.sensors.sensor_sampling import (
        prepare_sensors,
    )

    return prepare_sensors([], Environment())


@pytest.mark.parametrize(
    "cls", (AttitudeMEKF, AttitudeEKF, AttitudeSequentialUKF, AttitudeBatchedUKF, AttitudeSequentialSRUKF)
)
def test_options_default_to_dynamics_and_validate(cls):
    size = 7 if cls is AttitudeEKF else 6
    q, w, p = np.array([1.0, 0, 0, 0]), np.zeros(3), np.eye(size) * 1e-3
    estimator = cls(q, w, p, 1e-8)
    assert estimator.propagation == "dynamics"
    assert estimator.inertia is None and estimator.control_noise is None
    assert estimator.disturbance_torques == ()
    configured = cls(
        q, w, p, 1e-8, propagation="constant_rate", inertia=np.diag([1.0, 2.0, 3.0]),
        disturbance_torques=("drag", "gravity_gradient"), control_noise=[1e-4, 0.1],
    )
    assert configured.propagation == "constant_rate"
    np.testing.assert_array_equal(configured.inertia, np.diag([1.0, 2.0, 3.0]))
    assert configured.disturbance_torques == ("drag", "gravity_gradient")
    np.testing.assert_array_equal(configured.control_noise, [1e-4, 0.1])
    for bad in (
        dict(propagation="rk4"),
        dict(inertia=np.diag([1.0, -1.0, 1.0])),
        dict(disturbance_torques=("sgp4",)),
        dict(disturbance_torques=("drag", "drag")),
        dict(control_noise=[-1.0]),
    ):
        with pytest.raises(ValueError):
            cls(q, w, p, 1e-8, **bad)


# Hand-computed torques: m x (R B) for the magnetorquers, d x (R B) for the
# residual dipole and 3 mu / r^3 rhat x (J rhat) for gravity gradient, with
# the field and position interpolated linearly at the requested fraction.
_MTQ_AXES = np.array([[1.0, 0.0, 0.0], [0.0, 0.6, 0.8], [0.0, -0.8, 0.6]])
_COMMAND = np.array([0.2, -0.4, 0.3])
_DIPOLE = np.array([0.05, -0.03, 0.02])
_FIELD = (np.array([2.0e-5, -1.0e-5, 3.0e-5]), np.array([2.4e-5, -0.6e-5, 2.6e-5]))
_POSITION = (np.array([7.0e6, 1.0e5, -2.0e5]), np.array([6.9e6, 3.0e5, -1.0e5]))
_J = np.array([0.13, 0.10, 0.05])
_MU = 3.986004418e14
_Q = np.array([0.9, 0.1, -0.3, 0.2]) / np.linalg.norm([0.9, 0.1, -0.3, 0.2])


def _torque_model(flags: int) -> Any:
    return process_model(
        1, flags, np.diag(_J), EMPTY3, EMPTY, _MTQ_AXES, np.zeros(3), EMPTY3, EMPTY3, EMPTY,
        EMPTY, EMPTY3, _DIPOLE, _MU,
    )


def _torque_inputs():
    start, end = np.zeros(ENVIRONMENT_SIZE), np.zeros(ENVIRONMENT_SIZE)
    start[0:3], end[0:3] = _POSITION
    start[6:9], end[6:9] = _FIELD
    return (_COMMAND.copy(), EMPTY.copy(), start, end)


def _cross(a, b):
    return np.array([a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]])


def test_magnetic_and_gravity_torques_match_hand_computation():
    s = 0.25
    r = _body_from_inertial(_Q)
    field_b = r @ ((1 - s) * _FIELD[0] + s * _FIELD[1])
    mtq = _cross(_MTQ_AXES.T @ _COMMAND, field_b)
    np.testing.assert_allclose(
        body_torque(_Q, _torque_model(0), _torque_inputs(), s), mtq,
        rtol=0, atol=1e-12 * np.linalg.norm(mtq),
    )
    position = (1 - s) * _POSITION[0] + s * _POSITION[1]
    radius = np.linalg.norm(position)
    radial = r @ position / radius
    gg = 3.0 * _MU / radius**3 * _cross(radial, _J * radial)
    expected = mtq + _cross(_DIPOLE, field_b) + gg
    np.testing.assert_allclose(
        body_torque(_Q, _torque_model(RESIDUAL_DIPOLE | GRAVITY_GRADIENT), _torque_inputs(), s),
        expected, rtol=0, atol=1e-12 * np.linalg.norm(expected),
    )


def test_magnetorquer_columns_of_the_jacobian():
    """B[3:6, j] = J^-1 (a_j x R B_start); the attitude rows are zero."""
    field_b = _body_from_inertial(_Q) @ _FIELD[0]
    _, b = error_jacobians(_Q, np.array([0.01, -0.02, 0.03]), _torque_model(0), _torque_inputs())
    assert b.shape == (6, 3)
    for j in range(3):
        expected = _cross(_MTQ_AXES[j], field_b) / _J
        assert np.all(b[:3, j] == 0.0)
        np.testing.assert_allclose(b[3:, j], expected, rtol=0, atol=1e-12 * np.linalg.norm(expected))


def test_attitude_dependent_torque_block_of_the_transition_matches_the_rk4_step():
    """The rate-from-attitude block of Phi for magnetorquer, residual dipole and gravity gradient.

    The commanded moment plus the residual dipole is 1.5 A m^2 along the body
    field, so the step-start torque is only the 1e-7 N m gravity gradient and
    the start-of-step Jacobian holds over the step, while d(m x R B)/dtheta
    is still |m| |B| / J ~ 5e-4 s^-2. With dt = 2 s the block is ~1e-3: a
    wrong sign would be off by ~2e-3. Phi is the exact derivative of the RK4
    step (issue #882, part 4); exp(F dt) differed from it by 8.9e-6 here,
    the linearization over the step.
    """
    model = _torque_model(RESIDUAL_DIPOLE | GRAVITY_GRADIENT)
    start = np.zeros(ENVIRONMENT_SIZE)
    start[0:3], start[6:9] = _POSITION[0], _FIELD[0]
    field_b = _body_from_inertial(_Q) @ _FIELD[0]
    # The torquer axes are orthonormal rows, so the command is A (m - d).
    command = _MTQ_AXES @ (1.5 * field_b / np.linalg.norm(field_b) - _DIPOLE)
    inputs = (command, EMPTY.copy(), start, start.copy())
    w, dt = np.array([0.002, -0.0015, 0.0025]), 2.0
    phi = error_transition(_Q, w, model, inputs, dt, np.zeros(8, dtype=np.int64), 0)[2]
    expected = _numerical_transition(_Q, w, model, inputs, dt)
    assert np.abs(expected[3:, :3]).max() > 8e-4
    np.testing.assert_allclose(phi, expected, rtol=0, atol=1e-10)


def test_continuous_torque_and_rate_blocks_match_numerical_derivatives():
    """F[3:, :3] and F[3:, 3:] against Richardson derivatives of the acceleration.

    The formulas replace a 1e-6 central difference that was good to about
    1e-7 of the block; the reference here is good to about 1e-12.
    """
    model: Any = _torque_model(RESIDUAL_DIPOLE | GRAVITY_GRADIENT)
    inputs: Any = _torque_inputs()
    w = np.array([0.01, -0.02, 0.03])
    f: np.ndarray = _PROCESS.error_jacobians(_Q, w, model, inputs)[0]

    def acceleration(q: np.ndarray, rate: np.ndarray) -> np.ndarray:
        return np.asarray(_PROCESS.rates(q, rate, EMPTY, model, inputs, 0.0)[0], dtype=float)

    attitude = left_attitude_jacobian(lambda x: acceleration(x, w), _Q)
    rate = jacobian(lambda x: acceleration(_Q, x), w)
    assert relative_error(f[3:, :3], attitude) < 1e-10
    assert relative_error(f[3:, 3:], rate) < 1e-10


def test_zero_diffusion_and_positive_diffusion_do_not_share_a_tolerance() -> None:
    model = _torque_model(0)
    inputs = _torque_inputs()
    inputs[0][:] = 0.0
    rate = np.zeros(3)
    for strength in (0.0, 1e-24, 0.1):
        psd = np.eye(3) * strength
        dt = 0.25
        # At rest with zero torque the rate is an integrated white noise
        # process and the left attitude error integrates minus the rate.
        qd = _PROCESS.acceleration_noise(_Q, rate, psd, model, inputs, dt)
        expected = np.kron(np.array([[dt**3 / 3, -(dt**2) / 2], [-(dt**2) / 2, dt]]), psd)
        np.testing.assert_allclose(qd, expected, rtol=2e-13, atol=0)
