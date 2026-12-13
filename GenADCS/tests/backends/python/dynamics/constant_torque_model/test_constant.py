"""Python ConstantTorqueModel: hand-computed values and input validation."""

import numpy as np
import pytest

from GenADCS.backends.python.dynamics.constant_torque_model import (
    ConstantTorqueModel,
    constant_torque,
)
from GenADCS.backends.python.helpers.random.philox import standard_normals
from GenADCS.backends.python.noise import GaussianWhiteNoise, Noise, UniformNoise

TORQUE = np.array([1e-6, -2e-6, 3e-6])


def test_noise_free_torque_is_returned_at_every_tick() -> None:
    model = ConstantTorqueModel(TORQUE)
    np.testing.assert_array_equal(model.noise_factor, np.zeros((3, 3)))
    for tick in (0, 1, 999):
        np.testing.assert_array_equal(model.evaluate(seed=4, tick=tick), TORQUE)


def test_noise_is_factor_times_philox_draw_on_the_disturbance_stream() -> None:
    covariance = np.array([[4e-14, 1e-14, 0.0], [1e-14, 9e-14, 0.0], [0.0, 0.0, 1e-14]])
    model = ConstantTorqueModel(TORQUE, noise=Noise(covariance))
    factor = np.linalg.cholesky(covariance)
    np.testing.assert_allclose(model.noise_factor @ model.noise_factor.T, covariance, rtol=1e-12)
    z = standard_normals(np.uint64(8), 3, 0x60000000 + 2, 3)
    np.testing.assert_allclose(
        model.evaluate(seed=8, tick=3, stream=0x60000000 + 2), TORQUE + factor @ z, rtol=0, atol=1e-21
    )
    white = ConstantTorqueModel(TORQUE, noise=GaussianWhiteNoise(2e-7))
    np.testing.assert_array_equal(white.noise_factor, 2e-7 * np.eye(3))


def test_kernel_matches_model() -> None:
    factor = 1e-7 * np.eye(3)
    np.testing.assert_array_equal(
        constant_torque(TORQUE, factor, 1, 2, 0x60000000),
        ConstantTorqueModel(TORQUE, GaussianWhiteNoise(1e-7)).evaluate(1, 2),
    )


@pytest.mark.parametrize("torque", [np.ones(2), [1.0, np.nan, 0.0], [[1.0, 0.0, 0.0]]])
def test_invalid_torque_raises(torque: object) -> None:
    with pytest.raises(ValueError, match="torque_b"):
        ConstantTorqueModel(torque)


def test_unsupported_or_unconfigured_noise_raises() -> None:
    with pytest.raises(TypeError, match="noise must be"):
        ConstantTorqueModel(TORQUE, noise=UniformNoise(-1.0, 1.0))
    with pytest.raises(TypeError, match="3x3 covariance"):
        ConstantTorqueModel(TORQUE, noise=Noise())
    with pytest.raises(ValueError, match="3x3"):
        ConstantTorqueModel(TORQUE, noise=Noise(np.eye(2)))
    with pytest.raises(ValueError, match="standard_deviation"):
        ConstantTorqueModel(TORQUE, noise=GaussianWhiteNoise(-1.0))
