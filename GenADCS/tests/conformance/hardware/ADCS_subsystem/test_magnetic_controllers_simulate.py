"""``BCross``, ``Lovera`` and ``Wisniewski`` through ``simulate()`` on every backend.

Each law is written here in NumPy from its documented formula and applied to
that run's own recorded readings and state, so no backend is the reference
for another:

* ``BCross``: ``m = k (w x B) / |B|^2`` from the gyroscope and magnetometer
  readings;
* ``Lovera``: ``m = B x tau / |B|^2`` with ``tau = -eps^2 Kp e - eps Kd w``;
* ``Wisniewski``: ``m = (B / |B|) x u`` with ``u = -Kp e - Kd w`` in A m².

where ``e`` is minus the vector part of ``q (x) q_goal^-1`` taken on the short
way round, ``w`` is the body rate (the goal is at rest) and ``B`` is the
magnetometer reading. With ``gyro_compensation``, ``Lovera`` adds ``w x (J w)``
to ``tau`` and ``Wisniewski`` adds ``w x (J w) / |B|`` to ``u``. Both use the true
state. The three magnetorquers lie along the body axes and never saturate, so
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
    WISNIEWSKI_KD,
    WISNIEWSKI_KP,
    run_magnetic_controller,
)


def _attitude_error(attitude: np.ndarray) -> np.ndarray:
    """Minus the vector part of ``q (x) q_goal^-1`` (Hamilton, scalar first)."""
    w, v = attitude[:, 0], attitude[:, 1:]
    gw, gv = GOAL[0], -GOAL[1:]
    scalar = w * gw - v @ gv
    vector = w[:, None] * gv + gw * v + np.cross(v, gv)
    return -np.sign(scalar)[:, None] * vector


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
    strength = np.sqrt(field_squared)
    feedback = -error @ WISNIEWSKI_KP.T - rate @ WISNIEWSKI_KD.T + gyroscopic / strength
    return np.cross(field / strength, feedback)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("solver_name", SOLVERS)
@pytest.mark.parametrize(
    ("law", "compensate"),
    [(law, False) for law in LAWS] + [("lovera", True), ("wisniewski", True)],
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
        # The unit field preserves dipole units. The reference is a full
        # torque in N m, including the component the rods cannot deliver.
        field = fields["magnetometer_reading"]
        strength = np.linalg.norm(field, axis=1, keepdims=True)
        error = _attitude_error(fields["satellite_attitude"])
        rate = fields["satellite_rate"]
        reference = -strength * (error @ WISNIEWSKI_KP.T + rate @ WISNIEWSKI_KD.T)
        if compensate:
            reference += np.cross(rate, rate @ INERTIA.T)
        np.testing.assert_allclose(fields["reference_torque"], reference, rtol=0.0, atol=1e-16)
        unit = field / strength
        transverse = reference - unit * np.sum(unit * reference, axis=1, keepdims=True)
        np.testing.assert_allclose(np.cross(command, field), transverse, rtol=0.0, atol=1e-16)
