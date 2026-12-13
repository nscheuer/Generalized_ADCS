from types import SimpleNamespace

import numpy as np
import pytest

from GenADCS.backends.python.dynamics.gravity_gradient_model import (
    StaticGravityGradientModel,
    static_gravity_gradient_torque,
)


def test_gravity_gradient_torque_known_orientation_and_zero_sphere() -> None:
    inertia = np.diag([2.0, 3.0, 4.0])
    q = np.array([1.0, 0.0, 0.0, 0.0])
    pos = np.array([1.0, 1.0, 0.0]) * 7e6
    tau = static_gravity_gradient_torque(pos, q, inertia, 3.986e14)
    # tau = 3 mu / r^3 * rhat x (I rhat). With rhat = (1, 1, 0) / sqrt(2) and
    # I = diag(2, 3, 4): rhat x (I rhat) = (0, 0, (3 - 2) / 2), so
    # tau_z = 1.5 mu / r^3 with r = 7e6 sqrt(2) m.
    expected_z = 1.5 * 3.986e14 / (7e6 * np.sqrt(2.0)) ** 3  # 6.163e-7 N m
    np.testing.assert_allclose(tau, [0.0, 0.0, expected_z], rtol=1e-13, atol=1e-21)
    assert (
        np.linalg.norm(static_gravity_gradient_torque(pos, q, np.eye(3) * 4, 3.986e14))
        == 0
    )
    with pytest.raises(ValueError, match="body's centre"):
        static_gravity_gradient_torque(np.zeros(3), q, inertia, 3.986e14)


@pytest.mark.parametrize(
    "inertia",
    [
        np.ones((2, 2)),
        np.full((3, 3), np.nan),
        np.array([[1, 1, 0], [0, 1, 0], [0, 0, 1]]),
    ],
)
def test_model_rejects_bad_inertia(inertia: np.ndarray) -> None:
    with pytest.raises(ValueError):
        StaticGravityGradientModel(SimpleNamespace(inertia=inertia))



@pytest.mark.parametrize("angle", [0.3, -1.1, 2.0])
def test_gravity_gradient_torque_follows_sin_two_theta_law(angle: float) -> None:
    """Attitude ``q = (cos(theta/2), 0, 0, sin(theta/2))``, body on inertial x.

    ``q`` is body-from-inertial and its Hamilton rotation matrix is the
    inertial-to-body matrix, so the radial line in the body frame is
    ``(cos theta, sin theta, 0)`` and
    ``tau_z = (3 mu / (2 r^3)) (I_y - I_x) sin(2 theta)``. The body axes are
    turned by ``-theta`` about z, so for ``I_y > I_x`` this torque turns the
    minimum-inertia x axis back toward the radial line.
    """
    inertia = np.diag([2.0, 3.0, 4.0])
    mu, radius = 3.986004418e14, 6.9e6
    q = np.array([np.cos(0.5 * angle), 0.0, 0.0, np.sin(0.5 * angle)])
    tau = static_gravity_gradient_torque(
        np.array([radius, 0.0, 0.0]), q, inertia, mu
    )
    expected_z = 1.5 * mu / radius**3 * (3.0 - 2.0) * np.sin(2.0 * angle)
    np.testing.assert_allclose(tau, [0.0, 0.0, expected_z], rtol=1e-12, atol=1e-20)
