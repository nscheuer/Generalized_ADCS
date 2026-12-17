"""Conformance tests for QuaternionPD and quaternion_pd_step across all backends."""

from importlib import import_module
from typing import Any

import numpy as np
import pytest


def _feedback_module(adcs_api: Any) -> Any:
    return import_module(f"{adcs_api.__name__}.controllers.feedback")


def test_quaternion_pd_kind_and_gain_validation_conformance(adcs_api: Any) -> None:
    fb = adcs_api.QuaternionPD(0.5, (1.0, 1.2, 1.4))
    assert fb.kind == 2
    assert np.allclose(np.asarray(fb.kp), 0.5 * np.eye(3))
    assert np.allclose(np.asarray(fb.kd), np.diag((1.0, 1.2, 1.4)))

    with pytest.raises((ValueError, RuntimeError)):
        adcs_api.QuaternionPD(np.nan, 1.0)
    with pytest.raises((ValueError, RuntimeError)):
        adcs_api.QuaternionPD(0.5, np.inf)


def test_quaternion_pd_step_restoring_and_gyroscopic_conformance(adcs_api: Any) -> None:
    fb_mod = _feedback_module(adcs_api)
    q = np.array([np.cos(np.pi / 6.0), np.sin(np.pi / 6.0), 0.0, 0.0], dtype=np.float64)
    w = np.array([0.1, -0.2, 0.3], dtype=np.float64)
    qd = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    wd = np.array([0.05, 0.0, -0.1], dtype=np.float64)
    ff = np.array([0.01, -0.02, 0.03], dtype=np.float64)
    wheel_momenta = np.array([0.02, -0.01, 0.04], dtype=np.float64)
    inertia = np.diag((0.15, 0.12, 0.08)).astype(np.float64)
    wheel_axes = np.eye(3, dtype=np.float64)
    kp = 0.5 * np.eye(3, dtype=np.float64)
    kd = np.diag((1.0, 1.2, 1.4)).astype(np.float64)

    tau = fb_mod.quaternion_pd_step(
        q, w, qd, wd, ff, wheel_momenta, inertia, wheel_axes, kp, kd
    )

    q_e = np.array([-np.sin(np.pi / 6.0), 0.0, 0.0], dtype=np.float64)
    h_tot = inertia @ w + wheel_axes.T @ wheel_momenta
    expected = -(kp @ q_e) - (kd @ (w - wd)) + np.cross(w, h_tot) + ff
    assert np.allclose(tau, expected, atol=1e-12)


def test_quaternion_pd_shortest_path_sign_flip_conformance(adcs_api: Any) -> None:
    fb_mod = _feedback_module(adcs_api)
    q = np.array([np.cos(np.pi / 6.0), np.sin(np.pi / 6.0), 0.0, 0.0], dtype=np.float64)
    qd_pos = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    qd_neg = -qd_pos
    zeros = np.zeros(3, dtype=np.float64)
    inertia = np.diag((0.15, 0.12, 0.08)).astype(np.float64)
    kp = 0.5 * np.eye(3, dtype=np.float64)
    kd = 1.4 * np.eye(3, dtype=np.float64)

    tau_pos = fb_mod.quaternion_pd_step(
        q, zeros, qd_pos, zeros, zeros, zeros, inertia, np.eye(3), kp, kd
    )
    tau_neg = fb_mod.quaternion_pd_step(
        q, zeros, qd_neg, zeros, zeros, zeros, inertia, np.eye(3), kp, kd
    )
    assert tau_pos[0] > 0.0
    assert np.allclose(tau_pos[1:], 0.0, atol=1e-12)
    assert np.allclose(tau_pos, tau_neg, atol=1e-12)


@pytest.mark.parametrize("desired", [False, True])
@pytest.mark.parametrize("value", [0.0, np.nan, np.inf, 1e200])
def test_quaternion_pd_rejects_undefined_attitude_error(
    adcs_api: Any, desired: bool, value: float
) -> None:
    """An invalid relative rotation cannot be treated as zero tracking error."""
    q = np.array([1.0, 0.0, 0.0, 0.0])
    bad = np.array([value, value, 0.0, 0.0])
    current, target = (q, bad) if desired else (bad, q)
    zeros = np.zeros(3)
    eye = np.eye(3)
    with (
        np.errstate(invalid="ignore", over="ignore"),
        pytest.raises(ValueError, match="quaternion"),
    ):
        _feedback_module(adcs_api).quaternion_pd_step(
            current, zeros, target, zeros, zeros, np.empty(0), eye, np.empty((0, 3)), eye, eye
        )
