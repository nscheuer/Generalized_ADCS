"""Binding tests: plain-filter propagation keywords on the C++ and Rust classes."""

import pickle
from importlib import import_module
from typing import Any

import numpy as np
import pytest

IDENTITY = np.array([1.0, 0.0, 0.0, 0.0])
KINDS = (
    "AttitudeMEKF",
    "AttitudeEKF",
    "AttitudeSequentialUKF",
    "AttitudeBatchedUKF",
    "AttitudeSequentialSRUKF",
)


def _cls(backend: str, kind: str) -> Any:
    module = import_module(
        f"GenADCS.backends.{backend}.hardware.ADCS_subsystem.estimator.attitude_estimator"
    )
    return getattr(module, kind)


def _covariance(kind: str) -> np.ndarray:
    return np.eye(7 if kind == "AttitudeEKF" else 6) * 1e-3


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("backend", ("cpp", "rust"))
def test_defaults_match_the_python_reference(backend: str, kind: str) -> None:
    estimator = _cls(backend, kind)(IDENTITY, np.zeros(3), _covariance(kind), 1e-8)
    assert estimator.propagation == "dynamics"
    assert estimator.inertia is None
    assert tuple(estimator.disturbance_torques) == ()
    assert estimator.control_noise is None


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("backend", ("cpp", "rust"))
def test_keywords_round_trip(backend: str, kind: str) -> None:
    cls = _cls(backend, kind)
    estimator = cls(
        IDENTITY,
        np.zeros(3),
        _covariance(kind),
        1e-8,
        propagation="constant_rate",
        inertia=np.diag([0.1, 0.2, 0.3]),
        disturbance_torques=("gravity_gradient", "drag"),
        control_noise=np.array([1e-4, 2e-4, 0.05]),
    )
    assert estimator.propagation == "constant_rate"
    np.testing.assert_array_equal(estimator.inertia, np.diag([0.1, 0.2, 0.3]))
    assert tuple(estimator.disturbance_torques) == ("gravity_gradient", "drag")
    np.testing.assert_array_equal(estimator.control_noise, [1e-4, 2e-4, 0.05])
    if backend == "cpp":
        restored = pickle.loads(pickle.dumps(estimator))
        assert restored.propagation == "constant_rate"
        assert tuple(restored.disturbance_torques) == ("gravity_gradient", "drag")
        np.testing.assert_array_equal(restored.control_noise, [1e-4, 2e-4, 0.05])


@pytest.mark.parametrize(
    "bad",
    (
        {"propagation": "rk4"},
        {"inertia": np.diag([1.0, -1.0, 1.0])},
        {"disturbance_torques": ("sgp4",)},
        {"disturbance_torques": ("drag", "drag")},
        {"control_noise": np.array([-1.0])},
    ),
    ids=("mode", "inertia", "name", "duplicate", "noise"),
)
@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("backend", ("cpp", "rust"))
def test_invalid_keywords_raise_value_error(backend: str, kind: str, bad: dict) -> None:
    with pytest.raises(ValueError):
        _cls(backend, kind)(IDENTITY, np.zeros(3), _covariance(kind), 1e-8, **bad)
