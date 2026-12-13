"""ConstantTorqueModel conformance on every backend against hand-computed values."""

from typing import Any

import numpy as np

from GenADCS.backends.python.helpers.random.philox import standard_normals


def test_noise_free_and_noisy_torque(dynamics_api: Any) -> None:
    torque = np.array([1e-6, -2e-6, 3e-6])
    model = dynamics_api.ConstantTorqueModel(torque)
    np.testing.assert_array_equal(model.evaluate(seed=3, tick=7), torque)
    noisy = dynamics_api.ConstantTorqueModel(torque, noise=_white(1e-7))
    # Philox draws are a separately tested helper, not the code under test.
    z = standard_normals(np.uint64(3), 7, 0x60000001, 3)
    np.testing.assert_allclose(
        noisy.evaluate(seed=3, tick=7, stream=0x60000001), torque + 1e-7 * z, rtol=0, atol=1e-22
    )


def _white(sigma: float) -> Any:
    from GenADCS.backends.python.noise import GaussianWhiteNoise

    return GaussianWhiteNoise(sigma)
