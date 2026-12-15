"""Binding tests: Python augmented estimators convert to their C++ counterparts for simulate()."""

from importlib import import_module
from typing import Any

import numpy as np
import pytest

from GenADCS.backends.python.hardware.ADCS_subsystem import (
    ADCSSubsystem,
    AugmentedAttitudeMEKF,
    AugmentedAttitudeSRUKF,
    AugmentedAttitudeUKF,
)
from GenADCS.backends.python.hardware.ADCS_subsystem.sensors import (
    AutonomousStarTracker,
    Gyroscope,
)

cpp_simulate = import_module("GenADCS.backends.cpp.simulate")
cpp_est = import_module(
    "GenADCS.backends.cpp.hardware.ADCS_subsystem.estimator.attitude_estimator"
)

IDENTITY = np.array([1.0, 0.0, 0.0, 0.0])
KINDS = [
    (AugmentedAttitudeMEKF, False),
    (AugmentedAttitudeUKF, True),
    (AugmentedAttitudeSRUKF, True),
]
KIND_IDS = [cls.__name__ for cls, _ in KINDS]

# Distinct, non-default inputs so a dropped or swapped setting cannot pass.
Q0 = np.array([0.9, 0.1, -0.2, 0.3]) / np.linalg.norm([0.9, 0.1, -0.2, 0.3])
W0 = np.array([0.01, -0.02, 0.03])
P0 = np.diag(np.arange(1.0, 22.0) * 1e-4)  # 6 + 3 bias + 6 inertia + 3 dipole + 3 torque
ACC_PSD = np.diag([1e-9, 2e-9, 3e-9])
BIAS_PSD = np.array([1e-12, 2e-12, 3e-12])
BIAS0 = np.array([1e-3, -2e-3, 3e-3])
INERTIA0_MATRIX = np.array(
    [[0.11, 0.004, -0.005], [0.004, 0.12, 0.006], [-0.005, 0.006, 0.13]]
)
# [Jxx, Jyy, Jzz, Jxy, Jxz, Jyz] of INERTIA0_MATRIX, written out by hand.
INERTIA0_VEC6 = np.array([0.11, 0.12, 0.13, 0.004, -0.005, 0.006])
INERTIA_PSD = np.array([1e-10, 2e-10, 3e-10, 4e-10, 5e-10, 6e-10])
DIPOLE0 = np.array([0.04, -0.05, 0.06])
DIPOLE_PSD = np.array([1e-8, 2e-8, 3e-8])
TORQUE0 = np.array([7e-6, -8e-6, 9e-6])
TORQUE_PSD = np.array([1e-14, 2e-14, 3e-14])
NOMINAL_INERTIA = np.diag([0.2, 0.3, 0.4])
UKF_PARAMS = {"alpha": 0.5, "beta": 3.0, "kappa": -1.0}
RECORD = ("estimated_sensor_biases", "estimated_inertia")


def _python_estimator(cls: Any, is_ukf: bool) -> Any:
    kwargs: dict[str, Any] = {
        "sensor_bias_psd": BIAS_PSD,
        "initial_sensor_bias": BIAS0,
        "estimate_inertia": True,
        "initial_inertia": INERTIA0_MATRIX,
        "inertia_psd": INERTIA_PSD,
        "estimate_residual_dipole": True,
        "initial_residual_dipole": DIPOLE0,
        "residual_dipole_psd": DIPOLE_PSD,
        "estimate_external_torque": True,
        "initial_external_torque": TORQUE0,
        "external_torque_psd": TORQUE_PSD,
        "inertia": NOMINAL_INERTIA,
        "record": RECORD,
    }
    if is_ukf:
        kwargs.update(UKF_PARAMS)
    return cls(Q0, W0, P0, ACC_PSD, **kwargs)


def _python_adcs(estimator: Any) -> ADCSSubsystem:
    gyro = Gyroscope(
        np.zeros(3), IDENTITY, IDENTITY, 10.0, np.eye(3) * 1e-8, np.zeros(3),
        estimate_bias=True,
    )
    tracker = AutonomousStarTracker(
        np.zeros(3), IDENTITY, IDENTITY, 1.0, np.eye(3) * 1e-8, np.zeros(3)
    )
    return ADCSSubsystem(sensors=[gyro, tracker], estimator=estimator, N=10)


def _native_gyro_with_bias() -> Any:
    sensor = cpp_est.Sensor()
    sensor.code = 0
    sensor.noise_cholesky = np.eye(3) * 1e-4
    sensor.estimate_bias = True
    return sensor


@pytest.mark.parametrize(("cls", "is_ukf"), KINDS, ids=KIND_IDS)
def test_simulate_converter_passes_every_augmented_setting(cls: Any, is_ukf: bool) -> None:
    native = cpp_simulate._as_cpp_adcs(_python_adcs(_python_estimator(cls, is_ukf)))
    est = native.estimator

    assert type(est) is getattr(cpp_est, cls.__name__)
    np.testing.assert_allclose(est.quaternion, Q0, rtol=0, atol=1e-15)
    np.testing.assert_array_equal(est.rate, W0)
    np.testing.assert_array_equal(est.covariance, P0)
    np.testing.assert_array_equal(est.acceleration_psd, ACC_PSD)
    np.testing.assert_array_equal(est.sensor_bias_psd, BIAS_PSD)
    np.testing.assert_array_equal(est.initial_sensor_bias, BIAS0)
    assert est.estimate_inertia is True
    np.testing.assert_array_equal(est.initial_inertia, INERTIA0_VEC6)
    np.testing.assert_array_equal(est.inertia_psd, INERTIA_PSD)
    assert est.estimate_residual_dipole is True
    np.testing.assert_array_equal(est.initial_residual_dipole, DIPOLE0)
    np.testing.assert_array_equal(est.residual_dipole_psd, DIPOLE_PSD)
    assert est.estimate_external_torque is True
    np.testing.assert_array_equal(est.initial_external_torque, TORQUE0)
    np.testing.assert_array_equal(est.external_torque_psd, TORQUE_PSD)
    np.testing.assert_array_equal(est.inertia, NOMINAL_INERTIA)
    assert est.record == frozenset(RECORD)
    if is_ukf:
        assert (est.alpha, est.beta, est.kappa) == (0.5, 3.0, -1.0)

    # The native sampler seeds its augmented state from this configuration.
    aug_state, aug_psd, aug_meta, sensor_bias_map, nominal = est.build_augmented_config(
        [_native_gyro_with_bias()], np.eye(3)
    )
    np.testing.assert_array_equal(
        aug_state, np.concatenate([BIAS0, INERTIA0_VEC6, DIPOLE0, TORQUE0])
    )
    np.testing.assert_array_equal(
        aug_psd, np.concatenate([BIAS_PSD, INERTIA_PSD, DIPOLE_PSD, TORQUE_PSD])
    )
    # [n_bias, est_J, idx_J, est_dipole, idx_dipole, est_torque, idx_torque, n_aug]
    np.testing.assert_array_equal(aug_meta, [3, 1, 3, 1, 9, 1, 12, 15])
    np.testing.assert_array_equal(sensor_bias_map, [[0, 3]])
    np.testing.assert_array_equal(nominal, NOMINAL_INERTIA)


@pytest.mark.parametrize(("cls", "is_ukf"), KINDS, ids=KIND_IDS)
def test_simulate_converter_keeps_defaults_for_unused_blocks(cls: Any, is_ukf: bool) -> None:
    py_est = cls(
        IDENTITY, np.zeros(3), np.eye(9) * 1e-3, 1e-9,
        estimate_residual_dipole=True,
        initial_residual_dipole=DIPOLE0,
        residual_dipole_psd=2e-8,
    )
    est = cpp_simulate._to_cpp_estimator(py_est, cpp_est)

    assert type(est) is getattr(cpp_est, cls.__name__)
    assert est.sensor_bias_psd == 0.0
    assert est.initial_sensor_bias is None
    assert est.estimate_inertia is False
    assert est.estimate_external_torque is False
    assert est.inertia is None
    np.testing.assert_array_equal(est.initial_residual_dipole, DIPOLE0)
    np.testing.assert_array_equal(est.residual_dipole_psd, [2e-8, 2e-8, 2e-8])
    if is_ukf:
        # Default kappa = 3 - n, and n = 9 here (six states and the dipole).
        assert (est.alpha, est.beta, est.kappa) == (1.0, 2.0, -6.0)

    satellite_inertia = np.diag([0.5, 0.6, 0.7])
    aug_state, aug_psd, aug_meta, _, nominal = est.build_augmented_config([], satellite_inertia)
    np.testing.assert_array_equal(aug_state, DIPOLE0)
    np.testing.assert_array_equal(aug_psd, [2e-8, 2e-8, 2e-8])
    np.testing.assert_array_equal(aug_meta, [0, 0, 0, 1, 0, 0, 3, 3])
    # With no estimator inertia, the satellite inertia is the nominal model.
    np.testing.assert_array_equal(nominal, satellite_inertia)
