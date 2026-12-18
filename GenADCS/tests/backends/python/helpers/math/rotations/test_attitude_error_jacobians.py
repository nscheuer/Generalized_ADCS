"""The SO(3) and quaternion-error Jacobians of the attitude filters (issue #882)."""

import numpy as np
import pytest

from GenADCS.backends.python.helpers.math.rotations.sensor_kernels import (
    quaternion_error_jacobian,
    so3_left_jacobian,
    so3_left_jacobian_inverse,
)
from GenADCS.tests.conformance._numerical_jacobian import (
    jacobian,
    quaternion_exp,
    quaternion_multiply,
    random_quaternion,
    relative_error,
)


def _log(q: np.ndarray) -> np.ndarray:
    q = q / np.linalg.norm(q)
    q = q if q[0] >= 0.0 else -q
    n = np.linalg.norm(q[1:])
    return np.zeros(3) if n == 0.0 else q[1:] * (2.0 * np.arctan2(n, q[0]) / n)


@pytest.mark.parametrize("angle", [0.0, 1e-8, 1e-3, 9.9e-3, 1.01e-2, 0.5, 2.0, 3.1])
def test_left_jacobian_inverse_inverts_the_left_jacobian(angle: float) -> None:
    """Both sides of the 1e-2 rad series limit, up to nearly pi."""
    v = angle * np.array([1.0, -2.0, 0.5]) / np.linalg.norm([1.0, -2.0, 0.5])
    product = so3_left_jacobian(v) @ so3_left_jacobian_inverse(v)
    np.testing.assert_allclose(product, np.eye(3), rtol=0.0, atol=1e-14)


@pytest.mark.parametrize("angle", [1e-3, 0.5, 2.0, 3.0])
def test_left_jacobian_inverse_is_the_derivative_of_log(angle: float) -> None:
    """``Log(Exp(d) Exp(v)) = v + J_l(v)^-1 d`` to first order."""
    v = angle * np.array([0.3, 0.9, -0.2]) / np.linalg.norm([0.3, 0.9, -0.2])
    reference = jacobian(
        lambda d: _log(quaternion_multiply(quaternion_exp(d), quaternion_exp(v))), np.zeros(3)
    )
    assert relative_error(so3_left_jacobian_inverse(v), reference) < 1e-10


def test_quaternion_error_jacobian_gives_the_left_rotation_vector() -> None:
    """A change ``dq`` normalises to ``Exp(G dq) q / |q|``; ``G q = 0``."""
    rng = np.random.default_rng(5)
    for _ in range(20):
        q = random_quaternion(rng) * rng.uniform(0.5, 2.0)
        unit = q / np.linalg.norm(q)
        inverse = np.concatenate(([unit[0]], -unit[1:]))
        reference = jacobian(
            lambda x, inv=inverse: _log(quaternion_multiply(x / np.linalg.norm(x), inv)), q
        )
        g = quaternion_error_jacobian(q)
        assert relative_error(g, reference) < 1e-10
        np.testing.assert_allclose(g @ q, np.zeros(3), atol=1e-14)
