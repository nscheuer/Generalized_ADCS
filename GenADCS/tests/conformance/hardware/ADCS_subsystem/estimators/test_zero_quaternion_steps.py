"""Every filter's step functions reject a zero quaternion with ValueError.

The filter classes check their initial quaternion; this covers the predict
and correct functions, which take the quaternion directly. A zero must not
come back as zeros, NaN or the identity on any backend.
"""

from importlib import import_module
from typing import Any

import numpy as np
import pytest

ZERO = np.zeros(4)
PSD = 1e-5 * np.eye(3)
UKF = (1.0, 2.0, 0.0)

# Python module, Python function, C++ and Rust function, covariance size.
PLAIN = [
    ("attitude_mekf", "predict", "predict", 6, ()),
    ("attitude_ekf", "predict", "ekf_predict", 7, ()),
    ("attitude_sequential_ukf", "predict", "ukf_predict", 6, UKF),
    ("attitude_sequential_srukf", "predict", "srukf_predict", 6, UKF),
    ("attitude_batched_ukf", "predict", "batched_ukf_predict", 6, UKF),
]
AUGMENTED = [
    ("AugmentedAttitudeMEKF", "predict_augmented", ()),
    ("AugmentedAttitudeUKF", "predict_augmented_ukf", (0.5, 2.0, 0.0)),
    ("AugmentedAttitudeSRUKF", "predict_augmented_srukf", (0.5, 2.0, 0.0)),
]


def _backend(adcs_api: Any) -> str:
    return adcs_api.__name__.split(".")[2]


def _function(adcs_api: Any, python_module: str, python_name: str, native_name: str) -> Any:
    package = f"{adcs_api.__name__}.estimator.attitude_estimator"
    backend = _backend(adcs_api)
    if backend == "python":
        return getattr(import_module(f"{package}.{python_module}"), python_name)
    if backend == "cpp":
        return getattr(import_module(f"{package}._attitude_estimator"), native_name)
    return getattr(import_module(package), native_name)


@pytest.mark.parametrize("dt", [0.25, 0.0], ids=["dt", "zero_dt"])
@pytest.mark.parametrize(
    ("module", "python_name", "native_name", "size", "extra"),
    PLAIN,
    ids=[spec[0] for spec in PLAIN],
)
def test_plain_predict_rejects_a_zero_quaternion(
    adcs_api: Any,
    module: str,
    python_name: str,
    native_name: str,
    size: int,
    extra: tuple[Any, ...],
    dt: float,
) -> None:
    predict = _function(adcs_api, module, python_name, native_name)
    with pytest.raises(ValueError, match="quaternion"):
        predict(ZERO, np.zeros(3), np.eye(size), PSD, dt, *extra)


@pytest.mark.parametrize(
    ("module", "native_name", "size"),
    [("attitude_mekf", "correct", 6), ("attitude_ekf", "ekf_correct", 7)],
    ids=["mekf", "ekf"],
)
def test_correct_rejects_a_zero_quaternion(
    adcs_api: Any, module: str, native_name: str, size: int
) -> None:
    correct = _function(adcs_api, module, "correct", native_name)
    h = np.zeros((3, size))
    h[:, size - 3 :] = np.eye(3)
    # A rate residual leaves an additive EKF update with a zero attitude part.
    with pytest.raises(ValueError, match="quaternion"):
        correct(ZERO, np.zeros(3), np.eye(size), np.ones(3), h, np.eye(3))


@pytest.mark.parametrize("dt", [0.1, 0.0], ids=["dt", "zero_dt"])
@pytest.mark.parametrize(
    ("name", "predict_name", "extra"), AUGMENTED, ids=[spec[0] for spec in AUGMENTED]
)
def test_augmented_predict_rejects_a_zero_quaternion(
    adcs_api: Any, name: str, predict_name: str, extra: tuple[Any, ...], dt: float
) -> None:
    estimator = getattr(adcs_api, name)(
        np.array([1.0, 0.0, 0.0, 0.0]),
        np.zeros(3),
        np.eye(9),
        1e-5,
        estimate_external_torque=True,
        initial_external_torque=np.zeros(3),
        external_torque_psd=1e-10,
    )
    _, w, p, a = estimator.prepare()
    state, psd, meta, _, inertia = estimator.build_augmented_config([], np.eye(3))
    predict = getattr(
        import_module(f"{adcs_api.__name__}.estimator.attitude_estimator"), predict_name
    )
    with pytest.raises(ValueError, match="quaternion"):
        predict(
            ZERO,
            w,
            state,
            p,
            a,
            psd,
            meta,
            inertia,
            np.zeros(3),
            np.zeros(3),
            np.zeros(3),
            dt,
            *extra,
        )
