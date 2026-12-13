"""C++ and Rust bindings of the constant-torque and body-fixed force models."""

from importlib import import_module
from typing import Any

import numpy as np
import pytest


@pytest.fixture(params=("cpp", "rust"), ids=("cpp", "rust"))
def dynamics_backend(request: Any) -> Any:
    return import_module(f"GenADCS.backends.{request.param}.dynamics")


def test_models_are_exported_and_accept_numpy_inputs(dynamics_backend: Any) -> None:
    torque = dynamics_backend.ConstantTorqueModel(np.array([1e-6, 0.0, 0.0], dtype=np.float32))
    value = torque.evaluate(seed=1, tick=2)
    assert isinstance(value, np.ndarray) and value.dtype == np.float64 and value.shape == (3,)
    np.testing.assert_allclose(value, [1e-6, 0.0, 0.0], rtol=1e-7)
    leak = dynamics_backend.BodyFixedForceModel([1e-3, 0.0, 0.0], point_b=[0.0, 0.1, 0.0])
    force_i, torque_b = leak.evaluate([1.0, 0.0, 0.0, 0.0])
    assert force_i.shape == (3,) and torque_b.shape == (3,)
    np.testing.assert_allclose(torque_b, [0.0, 0.0, -1e-4], atol=1e-20)


def test_native_kernels_validate_shapes(dynamics_backend: Any) -> None:
    module = import_module(dynamics_backend.__name__ + "._dynamics")
    assert module.DISTURBANCE_STREAM == 0x60000000
    with pytest.raises((ValueError, TypeError)):
        module.constant_torque(np.ones(2), np.zeros((3, 3)), 0, 0)
    with pytest.raises((ValueError, TypeError)):
        module.body_fixed_force(np.ones(3), np.ones(3), np.ones(3), np.zeros((3, 3)), 0, 0)
