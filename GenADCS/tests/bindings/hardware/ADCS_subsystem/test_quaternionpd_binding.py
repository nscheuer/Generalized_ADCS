"""Python binding behavior for native QuaternionPD and quaternion_pd_step."""

from importlib import import_module
from typing import Any

import numpy as np
import pytest


def test_quaternion_pd_binding_types_and_shapes(
    subsystem_backend: Any, subsystem_backend_name: str
) -> None:
    fb_mod = import_module(
        f"GenADCS.backends.{subsystem_backend_name}.hardware.ADCS_subsystem.controllers.feedback"
    )
    fb = subsystem_backend.QuaternionPD(0.5, (1.0, 1.2, 1.4))
    assert fb.kind == 2
    assert isinstance(fb, subsystem_backend.Feedback)
    assert fb_mod.QuaternionPD(0.5, 1.4).kind == 2
    assert np.allclose(np.asarray(fb.kp), 0.5 * np.eye(3))
    assert np.allclose(np.asarray(fb.kd), np.diag((1.0, 1.2, 1.4)))

    with pytest.raises((ValueError, RuntimeError)):
        subsystem_backend.QuaternionPD(np.nan, 1.0)
    with pytest.raises((ValueError, RuntimeError)):
        subsystem_backend.QuaternionPD(0.5, np.inf)

    q = np.array([np.cos(np.pi / 6.0), np.sin(np.pi / 6.0), 0.0, 0.0], dtype=np.float64)
    w = np.array([0.1, -0.2, 0.3], dtype=np.float64)
    qd = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    wd = np.zeros(3, dtype=np.float64)
    ff = np.zeros(3, dtype=np.float64)
    wheel_momenta = np.array([0.02, -0.01, 0.04], dtype=np.float64)
    inertia = np.diag((0.15, 0.12, 0.08)).astype(np.float64)
    wheel_axes = np.eye(3, dtype=np.float64)
    kp = 0.5 * np.eye(3, dtype=np.float64)
    kd = np.diag((1.0, 1.2, 1.4)).astype(np.float64)

    tau = fb_mod.quaternion_pd_step(
        q, w, qd, wd, ff, wheel_momenta, inertia, wheel_axes, kp, kd
    )
    assert isinstance(tau, np.ndarray)
    assert tau.shape == (3,)
    assert tau.dtype == np.float64
