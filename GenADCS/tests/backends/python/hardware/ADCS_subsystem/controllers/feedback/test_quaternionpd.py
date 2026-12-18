"""Tests for QuaternionPD."""

import numpy as np
import pytest

from GenADCS.backends.python.hardware import QuaternionPD
from GenADCS.backends.python.hardware.ADCS_subsystem.controllers.feedback import (
    FB_QUATERNION_PD,
    quaternion_pd_step,
)
from GenADCS.backends.python.hardware.ADCS_subsystem.controllers.feedback.feedback import (
    to_gain_matrix,
)

_step = getattr(quaternion_pd_step, "py_func", quaternion_pd_step)


def test_quaternion_pd_gain_validation() -> None:
    fb = QuaternionPD(kp=0.5, kd=(1.0, 1.2, 1.4))
    assert fb.kind == FB_QUATERNION_PD
    kp, kd = fb.to_matrices()
    assert kp.shape == (3, 3) and kd.shape == (3, 3)
    with pytest.raises(ValueError):
        QuaternionPD(kp=np.nan, kd=1.0)
    with pytest.raises(ValueError):
        QuaternionPD(kp=0.5, kd=np.inf)


def test_explicit_definiteness_checks_remain_available() -> None:
    with pytest.raises(ValueError, match="positive definite"):
        to_gain_matrix(0.0, "kp", require_spd=True)
    with pytest.raises(ValueError, match="positive semidefinite"):
        to_gain_matrix(-1.0, "kd", require_spd=False)
    gain = 1e-9 * np.array([[1, 9, 0], [0, 1, 0], [0, 0, 1]])
    np.testing.assert_array_equal(QuaternionPD(0.0, gain).kd, gain)
    with pytest.raises(ValueError, match="symmetric"):
        to_gain_matrix(gain, "kd", require_spd=False)


def test_quaternion_pd_step_restoring_and_gyroscopic_torque() -> None:
    q = np.array([np.cos(np.pi / 6.0), np.sin(np.pi / 6.0), 0.0, 0.0])
    w = np.array([0.1, -0.2, 0.3])
    qd = np.array([1.0, 0.0, 0.0, 0.0])
    wd = np.array([0.05, 0.0, -0.1])
    ff = np.array([0.01, -0.02, 0.03])
    wheel_momenta = np.array([0.02, -0.01, 0.04])
    inertia = np.diag((0.15, 0.12, 0.08))
    wheel_axes = np.eye(3)
    kp = 0.5 * np.eye(3)
    kd = np.diag((1.0, 1.2, 1.4))

    tau = _step(q, w, qd, wd, ff, wheel_momenta, inertia, wheel_axes, kp, kd)

    q_e = np.array([-np.sin(np.pi / 6.0), 0.0, 0.0])
    h_tot = inertia @ w + wheel_axes.T @ wheel_momenta
    expected = -(kp @ q_e) - (kd @ (w - wd)) + np.cross(w, h_tot) + ff
    assert np.allclose(tau, expected, atol=1e-12)


def test_quaternion_pd_step_shortest_path_sign_flip() -> None:
    q = np.array([np.cos(np.pi / 6.0), np.sin(np.pi / 6.0), 0.0, 0.0])
    qd_pos = np.array([1.0, 0.0, 0.0, 0.0])
    qd_neg = -qd_pos
    w = np.zeros(3)
    inertia = np.diag((0.15, 0.12, 0.08))
    kp = 0.5 * np.eye(3)
    kd = 1.4 * np.eye(3)

    tau_pos = _step(q, w, qd_pos, w, w, np.zeros(3), inertia, np.eye(3), kp, kd)
    tau_neg = _step(q, w, qd_neg, w, w, np.zeros(3), inertia, np.eye(3), kp, kd)
    assert tau_pos[0] > 0.0
    assert np.allclose(tau_pos[1:], 0.0, atol=1e-12)
    assert np.allclose(tau_pos, tau_neg, atol=1e-12)
