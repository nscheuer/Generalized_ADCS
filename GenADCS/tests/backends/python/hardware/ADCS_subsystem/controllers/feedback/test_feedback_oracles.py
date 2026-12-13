"""Controller identities that distinguish signs, frames, damping, and gain errors."""

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from GenADCS.backends.python.hardware.ADCS_subsystem.controllers.feedback import (
    mrp_feedback_linearized_step,
    quaternion_pd_step,
)


@pytest.mark.parametrize("sign", [-1.0, 1.0])
def test_pd_noncommuting_rotations(sign: float) -> None:
    # The scalar part of the relative quaternion is nonzero. Flipping the
    # target must not change the commanded torque.
    current = Rotation.from_rotvec([0.5, 0.3, -0.2])
    desired = Rotation.from_rotvec([0.3, -0.6, 0.4])
    q = current.as_quat()[[3, 0, 1, 2]]
    qd = sign * desired.as_quat()[[3, 0, 1, 2]]
    kp = np.diag([0.8, 0.4, 0.6])
    zero = np.zeros(3)
    u = quaternion_pd_step(
        q, zero, qd, zero, zero, np.zeros(0), np.eye(3), np.zeros((0, 3)), kp, np.eye(3)
    )
    expected = -kp @ (desired * current.inv()).as_quat(canonical=True)[:3]
    np.testing.assert_allclose(u, expected, atol=2e-14, rtol=0)


def test_mrp_damping_and_desired_acceleration_at_identity() -> None:
    # At the origin, sigma_dot = w / 4 and B_dot @ w vanishes.
    q = np.array([1.0, 0.0, 0.0, 0.0])
    w = np.array([0.1, -0.2, 0.3])
    wd = np.array([-0.1, 0.25, 0.0])
    accel = np.array([0.05, -0.03, 0.08])
    kd = np.diag([0.1, 0.2, 0.3])
    j = 0.15 * np.eye(3)
    ff = np.array([0.0, 0.0, 0.004])
    u = mrp_feedback_linearized_step(
        q, w, q, wd, accel, ff, np.zeros(0), j, j, np.zeros((0, 3)), np.eye(3), kd
    )
    np.testing.assert_allclose(u, j @ (accel - kd @ (w - wd)) + ff, atol=2e-14, rtol=0)


def test_mrp_short_way_across_shadow_boundary() -> None:
    # Roll +170 to -170 deg. Along x, B_xx = 1+s^2 and the nearest
    # desired coordinate is -1/s when the current coordinate is -s.
    theta = np.deg2rad(170.0)
    s = np.tan(theta / 4)
    q = np.array([np.cos(theta / 2), np.sin(theta / 2), 0.0, 0.0])
    zero = np.zeros(3)
    j = 0.15 * np.eye(3)
    u = mrp_feedback_linearized_step(
        q,
        zero,
        q * [1, -1, 1, 1],
        zero,
        zero,
        zero,
        np.zeros(0),
        j,
        j,
        np.zeros((0, 3)),
        0.5 * np.eye(3),
        np.eye(3),
    )
    expected = -4 * 0.15 * 0.5 * (1 / s - s) / (1 + s * s)
    np.testing.assert_allclose(u, [expected, 0.0, 0.0], atol=2e-14, rtol=0)
