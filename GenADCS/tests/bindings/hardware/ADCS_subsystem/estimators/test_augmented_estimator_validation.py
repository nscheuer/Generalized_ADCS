"""Validation tests for C++ augmented attitude estimators and free functions."""

from importlib import import_module
from typing import Any

import numpy as np
import pytest

IDENTITY = np.array([1.0, 0.0, 0.0, 0.0])


def _cpp_estimator_module() -> Any:
    return import_module(
        "GenADCS.backends.cpp.hardware.ADCS_subsystem.estimator.attitude_estimator"
    )


def _cpp_gyro_sensor(mod: Any) -> Any:
    sensor = mod.Sensor()
    sensor.code = 0
    sensor.offset = 0
    sensor.enabled = True
    sensor.noise_cholesky = np.eye(3) * 1e-3
    return sensor


@pytest.mark.parametrize(
    "cls_name",
    ["AugmentedAttitudeMEKF", "AugmentedAttitudeUKF", "AugmentedAttitudeSRUKF"],
)
def test_augmented_constructor_validation(
    subsystem_backend: Any, cls_name: str
) -> None:
    cls = getattr(subsystem_backend, cls_name)
    w = np.zeros(3)
    p6 = np.eye(6) * 0.1

    # Covariance smaller than 6 + min_aug
    with pytest.raises(ValueError):
        cls(
            IDENTITY,
            w,
            p6,
            1e-5,
            estimate_inertia=True,
            initial_inertia=np.array([1.0, 1.0, 1.0, 0.0, 0.0, 0.0]),
        )
    with pytest.raises(ValueError):
        cls(IDENTITY, w, p6, 1e-5, estimate_residual_dipole=True)
    with pytest.raises(ValueError):
        cls(IDENTITY, w, p6, 1e-5, estimate_external_torque=True)

    # Invalid sensor_bias_psd (C++ validates scalar/vector finiteness & nonnegativity)
    if "cpp" in getattr(subsystem_backend, "__name__", ""):
        with pytest.raises(ValueError):
            cls(IDENTITY, w, p6, 1e-5, sensor_bias_psd=-1.0)
        with pytest.raises(ValueError):
            cls(IDENTITY, w, p6, 1e-5, sensor_bias_psd=np.nan)
        with pytest.raises(ValueError):
            cls(IDENTITY, w, p6, 1e-5, sensor_bias_psd=np.array([-1.0]))
        with pytest.raises(ValueError):
            cls(IDENTITY, w, p6, 1e-5, sensor_bias_psd=np.zeros((2, 3)))
        with pytest.raises(ValueError):
            cls(
                IDENTITY,
                w,
                p6,
                1e-5,
                sensor_bias_psd=np.array([[1.0, 0.5], [0.0, 1.0]]),
            )

    # Invalid inertia_psd / dipole_psd / torque_psd
    with pytest.raises(ValueError):
        cls(
            IDENTITY,
            w,
            np.eye(12) * 0.1,
            1e-5,
            estimate_inertia=True,
            initial_inertia=np.array([1.0, 1.0, 1.0, 0.0, 0.0, 0.0]),
            inertia_psd=np.array([1.0, 1.0]),
        )
    with pytest.raises(ValueError):
        cls(
            IDENTITY,
            w,
            np.eye(9) * 0.1,
            1e-5,
            estimate_residual_dipole=True,
            residual_dipole_psd=-1e-6,
        )
    with pytest.raises(ValueError):
        cls(
            IDENTITY,
            w,
            np.eye(9) * 0.1,
            1e-5,
            estimate_external_torque=True,
            external_torque_psd=np.array([1.0, -1.0, 1.0]),
        )


@pytest.mark.parametrize(
    "fn_name,extra_args",
    [
        ("predict_augmented", ()),
        ("predict_augmented_ukf", (1.0, 2.0, 0.0)),
        ("predict_augmented_srukf", (1.0, 2.0, 0.0)),
    ],
)
def test_cpp_predict_augmented_dimension_validation(
    fn_name: str, extra_args: tuple[float, ...]
) -> None:
    mod = _cpp_estimator_module()
    predict_fn = getattr(mod, fn_name)
    q = IDENTITY
    w = np.zeros(3)
    aug0 = np.zeros(0)
    aug_psd0 = np.zeros(0)
    meta0 = np.zeros(8, dtype=np.int64)
    p6 = np.eye(6) * 0.1
    accel_psd = np.eye(3) * 1e-5
    nom_j = np.eye(3)
    zero3 = np.zeros(3)
    nan3 = np.full(3, np.nan)

    # Non-square p, p < 6x6, p != 6 + n_aug (for both dt=0.1 and dt=0.0)
    for bad_p in (np.eye(6, 7), np.eye(5), np.eye(9)):
        for dt in (0.1, 0.0):
            with pytest.raises(ValueError):
                predict_fn(
                    q, w, aug0, bad_p, accel_psd, aug_psd0, meta0,
                    nom_j, zero3, zero3, nan3, dt, *extra_args,
                )

    # aug_psd size mismatch and negative aug_psd
    with pytest.raises(ValueError):
        predict_fn(
            q, w, aug0, p6, accel_psd, np.zeros(3), meta0,
            nom_j, zero3, zero3, nan3, 0.1, *extra_args,
        )
    with pytest.raises(ValueError):
        meta3 = np.array([3, 0, 3, 0, 3, 0, 3, 3], dtype=np.int64)
        predict_fn(
            q, w, np.zeros(3), np.eye(9) * 0.1, accel_psd, np.full(3, -1e-6),
            meta3, nom_j, zero3, zero3, nan3, 0.1, *extra_args,
        )

    # Out-of-bounds aug_meta flags/indices/total
    for bad_meta in (
        np.array([0, 1, 0, 0, 0, 0, 0, 0], dtype=np.int64),
        np.array([0, 0, 0, 1, 0, 0, 0, 0], dtype=np.int64),
        np.array([0, 0, 0, 0, 0, 1, 0, 0], dtype=np.int64),
        np.array([0, 2, 0, 0, 0, 0, 0, 0], dtype=np.int64),
        np.array([0, 0, 0, 0, 0, 0, 0, 3], dtype=np.int64),
    ):
        with pytest.raises(ValueError):
            predict_fn(
                q, w, aug0, p6, accel_psd, aug_psd0, bad_meta,
                nom_j, zero3, zero3, nan3, 0.1, *extra_args,
            )

    # Invalid q / w
    with pytest.raises(ValueError):
        predict_fn(
            np.zeros(4), w, aug0, p6, accel_psd, aug_psd0, meta0,
            nom_j, zero3, zero3, nan3, 0.0, *extra_args,
        )
    with pytest.raises(ValueError):
        predict_fn(
            q, np.array([np.nan, 0.0, 0.0]), aug0, p6, accel_psd, aug_psd0,
            meta0, nom_j, zero3, zero3, nan3, 0.0, *extra_args,
        )


@pytest.mark.parametrize("backend", ("python", "cpp", "rust"))
def test_correct_augmented_dimension_validation(backend: str) -> None:
    mod = import_module(f"GenADCS.backends.{backend}.hardware.ADCS_subsystem.estimator.attitude_estimator")
    q = IDENTITY
    w = np.zeros(3)
    aug0 = np.zeros(0)
    p6 = np.eye(6) * 0.1
    res3 = np.zeros(3)
    h36 = np.eye(3, 6)
    r33 = np.eye(3) * 1e-4

    # Invalid p
    for bad_p in (np.eye(6, 7), np.eye(5), np.eye(9)):
        with pytest.raises(ValueError):
            mod.correct_augmented(q, w, aug0, bad_p, res3, h36, r33)

    # Empty residual
    with pytest.raises(ValueError):
        mod.correct_augmented(q, w, aug0, p6, np.zeros(0), np.zeros((0, 6)), np.zeros((0, 0)))

    # H shape mismatch
    with pytest.raises(ValueError):
        mod.correct_augmented(q, w, aug0, p6, res3, np.eye(2, 6), r33)
    with pytest.raises(ValueError):
        mod.correct_augmented(q, w, aug0, p6, res3, np.eye(3, 9), r33)
    with pytest.raises(ValueError):
        mod.correct_augmented(q, w, aug0, p6, res3, np.eye(2, 9), r33)

    # r_cov shape mismatch
    with pytest.raises(ValueError):
        mod.correct_augmented(q, w, aug0, p6, res3, h36, np.eye(2))
    with pytest.raises(ValueError):
        mod.correct_augmented(q, w, aug0, p6, res3, h36, np.eye(3, 4))


@pytest.mark.parametrize(
    "fn_name,extra_args",
    [
        ("step_augmented", ()),
        ("step_augmented_ukf", (None, 1.0, 2.0, 0.0)),
        ("step_augmented_srukf", (None, 1.0, 2.0, 0.0)),
    ],
)
def test_cpp_step_augmented_dimension_validation(
    fn_name: str, extra_args: tuple[Any, ...]
) -> None:
    mod = _cpp_estimator_module()
    step_fn = getattr(mod, fn_name)
    q = IDENTITY
    w = np.zeros(3)
    aug0 = np.zeros(0)
    aug_psd0 = np.zeros(0)
    meta0 = np.zeros(8, dtype=np.int64)
    p6 = np.eye(6) * 0.1
    accel_psd = np.eye(3) * 1e-5
    nom_j = np.eye(3)
    zero3 = np.zeros(3)
    readings = np.zeros(3)
    sensors = [_cpp_gyro_sensor(mod)]
    empty_map = np.zeros((0, 2), dtype=np.int64)

    # Invalid p
    for bad_p in (np.eye(6, 7), np.eye(5), np.eye(9)):
        with pytest.raises(ValueError):
            step_fn(
                q, w, aug0, bad_p, accel_psd, aug_psd0, meta0, empty_map,
                nom_j, zero3, zero3, 0.1, readings, sensors, *extra_args,
            )

    # Out-of-bounds sensor_bias_map
    bad_map = np.array([[0, 3]], dtype=np.int64)
    with pytest.raises(ValueError):
        step_fn(
            q, w, aug0, p6, accel_psd, aug_psd0, meta0, bad_map,
            nom_j, zero3, zero3, 0.1, readings, sensors, *extra_args,
        )
