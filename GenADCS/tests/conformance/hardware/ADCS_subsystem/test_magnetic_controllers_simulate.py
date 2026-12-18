"""``BCross``, ``Lovera``, ``Wisniewski`` and ``WisniewskiPD`` through ``simulate()``.

Each law is written here in NumPy from its documented formula and applied to
that run's own recorded readings and state, so no backend is the reference
for another:

* ``BCross``: ``m = k (w x B) / |B|^2`` from the gyroscope and magnetometer
  readings;
* ``Lovera``: ``m = B x tau / |B|^2`` with ``tau = -eps^2 Kp e - eps Kd w``;
* ``Wisniewski``: the sliding-mode law of GenADCS 0.2.2,
  ``s = J w + Lq e``, ``tau = J (w x w) - Lq de/dt - Ls s`` with
  ``de/dt = 0.5 (e_0 w + e x w)``, and ``m = B x tau / |B|^2``;
* ``WisniewskiPD``: ``m = (B / |B|) x u`` with ``u = -Kp e - Kd w`` in A m².

where ``e`` is minus the vector part of ``q (x) q_goal^-1`` taken on the short
way round, ``w`` is the body rate (the goal is at rest) and ``B`` is the
magnetometer reading. For ``Wisniewski`` the error is instead written as 0.2.2
wrote it, from the body-to-inertial quaternions. With ``gyro_compensation``,
``Lovera`` and ``Wisniewski`` add ``w x (J w)`` to ``tau`` and ``WisniewskiPD``
adds ``w x (J w) / |B|`` to ``u``. All use the true state. The three magnetorquers lie along the body axes and never saturate, so
the commands equal the dipole.
"""

import numpy as np
import pytest

from GenADCS.tests.conformance.hardware.ADCS_subsystem.magnetic_controller_scenarios import (
    BACKENDS,
    BCROSS_GAIN,
    DT,
    EPSILON,
    EVERY,
    GOAL,
    INERTIA,
    LAWS,
    LOVERA_KD,
    LOVERA_KP,
    MAX_DIPOLE,
    SOLVERS,
    TF,
    WISNIEWSKI_LAMBDA_Q,
    WISNIEWSKI_LAMBDA_S,
    WISNIEWSKI_PD_KD,
    WISNIEWSKI_PD_KP,
    run_magnetic_controller,
)


def _attitude_error(attitude: np.ndarray) -> np.ndarray:
    """Minus the vector part of ``q (x) q_goal^-1`` (Hamilton, scalar first)."""
    w, v = attitude[:, 0], attitude[:, 1:]
    gw, gv = GOAL[0], -GOAL[1:]
    scalar = w * gw - v @ gv
    vector = w[:, None] * gv + gw * v + np.cross(v, gv)
    return -np.sign(scalar)[:, None] * vector


def _sliding_torque(attitude: np.ndarray, rate: np.ndarray) -> np.ndarray:
    """The 0.2.2 sliding-mode torque, from its own body-to-inertial convention."""
    torques: list[np.ndarray] = []
    goal_b2i = GOAL * np.array([1.0, -1.0, -1.0, -1.0])
    for q_i2b, w in zip(attitude, rate):
        q_b2i = q_i2b * np.array([1.0, -1.0, -1.0, -1.0])
        # q_err = q_ref^-1 (x) q, short way round; 0.2.2 used its vector part.
        r = goal_b2i * np.array([1.0, -1.0, -1.0, -1.0])
        scalar_err = r[0] * q_b2i[0] - r[1:] @ q_b2i[1:]
        vector_err = r[0] * q_b2i[1:] + q_b2i[0] * r[1:] + np.cross(r[1:], q_b2i[1:])
        q_err = np.hstack(([scalar_err], vector_err))
        error = -q_err[1:] if q_err[0] < 0.0 else q_err[1:]
        surface = INERTIA @ w + WISNIEWSKI_LAMBDA_Q @ error
        scalar = np.sqrt(max(0.0, 1.0 - error @ error))
        skew = np.cross(error, np.eye(3)).T  # [error x]
        w_mat = np.vstack([-error, scalar * np.eye(3) + skew])
        error_rate = 0.5 * w @ w_mat.T
        torques.append(
            INERTIA @ np.cross(w, w)
            - WISNIEWSKI_LAMBDA_Q @ error_rate[1:4]
            - WISNIEWSKI_LAMBDA_S @ surface
        )
    return np.array(torques)


def _expected_dipole(law: str, fields: dict[str, np.ndarray], compensate: bool) -> np.ndarray:
    field = fields["magnetometer_reading"]
    field_squared = np.sum(field * field, axis=1, keepdims=True)
    if law == "bcross":
        return (
            BCROSS_GAIN * np.cross(fields["gyroscope_reading"], field) / field_squared
        )
    error = _attitude_error(fields["satellite_attitude"])
    rate = fields["satellite_rate"]
    gyroscopic = compensate * np.cross(rate, rate @ INERTIA.T)
    if law == "lovera":
        torque = -(EPSILON**2) * error @ LOVERA_KP.T - EPSILON * rate @ LOVERA_KD.T + gyroscopic
        return np.cross(field, torque) / field_squared
    if law == "wisniewski":
        torque = _sliding_torque(fields["satellite_attitude"], rate) + gyroscopic
        return np.cross(field, torque) / field_squared
    strength = np.sqrt(field_squared)
    feedback = -error @ WISNIEWSKI_PD_KP.T - rate @ WISNIEWSKI_PD_KD.T + gyroscopic / strength
    return np.cross(field / strength, feedback)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("solver_name", SOLVERS)
@pytest.mark.parametrize(
    ("law", "compensate"),
    [(law, False) for law in LAWS]
    + [("lovera", True), ("wisniewski", True), ("wisniewski_pd", True)],
)
def test_commanded_dipole_follows_the_documented_law(
    law: str, compensate: bool, solver_name: str, backend: str
) -> None:
    fields = run_magnetic_controller(law, solver_name, backend, compensate)
    rows = round(TF / (DT * EVERY)) + 1
    command = fields["commanded_magnetic_dipole"]
    assert command.shape == (rows, 3)
    expected = _expected_dipole(law, fields, compensate)
    # The commands are well above rounding and below the actuator limit, so
    # neither a zero command nor a clipped one can pass.
    assert np.abs(expected).max(axis=0).min() > 1e-2
    assert np.abs(expected).max() < 0.9 * MAX_DIPOLE
    # Same arithmetic on the same recorded numbers: worst seen 2e-16 A m^2.
    np.testing.assert_allclose(command, expected, rtol=0.0, atol=1e-12)

    if law == "wisniewski":
        # The reference is the full requested torque in N m.
        reference = _sliding_torque(fields["satellite_attitude"], fields["satellite_rate"])
        if compensate:
            rate = fields["satellite_rate"]
            reference += np.cross(rate, rate @ INERTIA.T)
        np.testing.assert_allclose(fields["reference_torque"], reference, rtol=0.0, atol=1e-16)
        field = fields["magnetometer_reading"]
        unit = field / np.linalg.norm(field, axis=1, keepdims=True)
        transverse = reference - unit * np.sum(unit * reference, axis=1, keepdims=True)
        np.testing.assert_allclose(np.cross(command, field), transverse, rtol=0.0, atol=1e-16)

    if law == "wisniewski_pd":
        # The unit field preserves dipole units. The reference is a full
        # torque in N m, including the component the rods cannot deliver.
        field = fields["magnetometer_reading"]
        strength = np.linalg.norm(field, axis=1, keepdims=True)
        error = _attitude_error(fields["satellite_attitude"])
        rate = fields["satellite_rate"]
        reference = -strength * (error @ WISNIEWSKI_PD_KP.T + rate @ WISNIEWSKI_PD_KD.T)
        if compensate:
            reference += np.cross(rate, rate @ INERTIA.T)
        np.testing.assert_allclose(fields["reference_torque"], reference, rtol=0.0, atol=1e-16)
        unit = field / strength
        transverse = reference - unit * np.sum(unit * reference, axis=1, keepdims=True)
        np.testing.assert_allclose(np.cross(command, field), transverse, rtol=0.0, atol=1e-16)
