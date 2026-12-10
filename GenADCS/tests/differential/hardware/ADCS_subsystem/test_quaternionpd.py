"""Differential tests for QuaternionPD and quaternion_pd_step across Python, C++, and Rust."""

from importlib import import_module
from typing import Any

import numpy as np


def _feedback_modules(adcs_backends: dict[str, Any]) -> dict[str, Any]:
    return {
        name: import_module(f"{api.__name__}.controllers.feedback")
        for name, api in adcs_backends.items()
    }


def _unit_quat(w: float, x: float, y: float, z: float) -> np.ndarray:
    q = np.array([w, x, y, z], dtype=np.float64)
    return q / np.linalg.norm(q)


def test_quaternion_pd_gain_matrices_match_across_backends(
    adcs_backends: dict[str, Any],
) -> None:
    kp_in = np.array([[0.6, 0.05, 0.0], [0.05, 0.5, -0.02], [0.0, -0.02, 0.4]])
    kd_in = (1.0, 1.2, 1.4)
    fbs = {name: api.QuaternionPD(kp_in, kd_in) for name, api in adcs_backends.items()}
    ref_kp = np.asarray(fbs["python"].kp)
    ref_kd = np.asarray(fbs["python"].kd)
    for name in ("cpp", "rust"):
        assert fbs[name].kind == fbs["python"].kind
        assert np.allclose(np.asarray(fbs[name].kp), ref_kp, atol=1e-12, rtol=1e-12), name
        assert np.allclose(np.asarray(fbs[name].kd), ref_kd, atol=1e-12, rtol=1e-12), name


def test_quaternion_pd_step_matches_across_backends(
    adcs_backends: dict[str, Any],
) -> None:
    mods = _feedback_modules(adcs_backends)
    inertia = np.array(
        [[0.15, 0.01, -0.005], [0.01, 0.12, 0.008], [-0.005, 0.008, 0.08]],
        dtype=np.float64,
    )
    s = 1.0 / np.sqrt(3.0)
    pyramid = np.array(
        [[s, s, s], [s, -s, s], [-s, s, s], [-s, -s, s]],
        dtype=np.float64,
    )
    kp = np.array([[0.6, 0.05, 0.0], [0.05, 0.5, -0.02], [0.0, -0.02, 0.4]], dtype=np.float64)
    kd = np.diag((1.0, 1.2, 1.4)).astype(np.float64)

    cases = [
        # Pure restoring torque
        (
            _unit_quat(np.cos(np.pi / 6.0), np.sin(np.pi / 6.0), 0.0, 0.0),
            np.zeros(3, dtype=np.float64),
            np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64),
            np.zeros(3, dtype=np.float64),
            np.zeros(3, dtype=np.float64),
            np.zeros(3, dtype=np.float64),
            np.eye(3, dtype=np.float64),
        ),
        # General 3D attitude, rates, wheel momenta (4-wheel pyramid), and feedforward
        (
            _unit_quat(0.7, -0.3, 0.5, -0.4),
            np.array([0.12, -0.08, 0.25], dtype=np.float64),
            _unit_quat(0.5, 0.5, -0.5, 0.5),
            np.array([-0.03, 0.04, -0.02], dtype=np.float64),
            np.array([0.01, -0.02, 0.015], dtype=np.float64),
            np.array([0.02, -0.01, 0.03, -0.015], dtype=np.float64),
            pyramid,
        ),
        # Negative scalar error quaternion (shortest-path sign flip)
        (
            _unit_quat(-0.8, 0.3, -0.4, 0.2),
            np.array([-0.05, 0.1, -0.15], dtype=np.float64),
            _unit_quat(0.9, -0.2, 0.3, 0.1),
            np.array([0.01, -0.01, 0.02], dtype=np.float64),
            np.zeros(3, dtype=np.float64),
            np.zeros(0, dtype=np.float64),
            np.zeros((0, 3), dtype=np.float64),
        ),
    ]

    for q, w, qd, wd, ff, wheel_momenta, wheel_axes in cases:
        outputs = {
            name: mod.quaternion_pd_step(
                q, w, qd, wd, ff, wheel_momenta, inertia, wheel_axes, kp, kd
            )
            for name, mod in mods.items()
        }
        ref = outputs["python"]
        for name in ("cpp", "rust"):
            assert np.allclose(outputs[name], ref, atol=1e-12, rtol=1e-12), name
