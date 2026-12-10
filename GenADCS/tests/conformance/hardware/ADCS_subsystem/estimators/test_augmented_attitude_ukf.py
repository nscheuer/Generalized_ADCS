"""Conformance tests for AugmentedAttitudeUKF across Python, C++, and Rust backends."""

from importlib import import_module
from typing import Any, cast

import numpy as np
import pytest

from GenADCS.backends.python.environment import IGRF14, Environment
from GenADCS.backends.python.environment.ephemeris import EphemerisModel
from GenADCS.backends.python.hardware.ADCS_subsystem.sensors import (
    AutonomousStarTracker,
    Gyroscope,
    Magnetometer,
    Sensor,
)
from GenADCS.backends.python.hardware.ADCS_subsystem.sensors.sensor_sampling import (
    prepare_sensors,
)

IDENTITY = np.array([1.0, 0.0, 0.0, 0.0])


def _backend_name(adcs_api: Any) -> str:
    return adcs_api.__name__.split(".")[2]


def _estimator_module(adcs_api: Any) -> Any:
    return import_module(f"{adcs_api.__name__}.estimator.attitude_estimator")


def _build_sensors(adcs_api: Any) -> tuple[list[Any], Any]:
    gyro = Gyroscope(
        np.zeros(3), IDENTITY, IDENTITY, 10.0, np.eye(3) * 1e-6, np.zeros(3), estimate_bias=True
    )
    tracker = AutonomousStarTracker(
        np.zeros(3), IDENTITY, IDENTITY, 10.0, np.eye(3) * 1e-6, np.zeros(3)
    )
    if _backend_name(adcs_api) == "cpp":
        s_cls = import_module(
            "GenADCS.backends.cpp.hardware.ADCS_subsystem.estimator.attitude_estimator._attitude_estimator"
        ).Sensor
        s_gyro = s_cls()
        s_gyro.code = 0
        s_gyro.offset = 0
        s_gyro.noise_std = 1e-3
        s_gyro.noise_cholesky = np.eye(3) * 1e-3
        s_gyro.estimate_bias = True
        s_tracker = s_cls()
        s_tracker.code = 2
        s_tracker.offset = 3
        s_tracker.noise_std = 1e-3
        s_tracker.noise_cholesky = np.eye(3) * 1e-3
        s_tracker.estimate_bias = False
        return [s_gyro, s_tracker], [s_gyro, s_tracker]

    step_sensors = prepare_sensors(
        cast(list[Sensor], [gyro, tracker]),
        Environment(ephemeris=cast(EphemerisModel, object())),
    )
    return [gyro, tracker], step_sensors


def test_augmented_ukf_constructor_prepare_and_config(adcs_api: Any) -> None:
    cfg_sensors, _ = _build_sensors(adcs_api)
    est = adcs_api.AugmentedAttitudeUKF(
        np.array([2.0, 0.0, 0.0, 0.0]),
        np.array([0.05, -0.02, 0.01]),
        np.eye(15) * 0.1,
        1e-5,
        sensor_bias_psd=1e-8,
        estimate_inertia=True,
        initial_inertia=np.diag([0.2, 0.15, 0.1]),
        inertia_psd=1e-9,
        alpha=0.5,
        beta=2.0,
        kappa=0.0,
    )
    np.testing.assert_allclose(est.quaternion, IDENTITY, atol=1e-14)
    np.testing.assert_allclose(est.ukf_params, [0.5, 2.0, 0.0], atol=1e-14)

    q, w, p, a = est.prepare()
    assert (q.shape, w.shape, p.shape, a.shape) == ((4,), (3,), (15, 15), (3, 3))

    aug_state, aug_psd, aug_meta, bias_map, nom_inertia = est.build_augmented_config(
        sensors=[cfg_sensors[0]], satellite_inertia=np.diag([0.3, 0.2, 0.1])
    )
    assert aug_state.shape == (9,)
    assert aug_psd.shape == (9,)
    assert tuple(aug_meta) == (3, 1, 3, 0, 9, 0, 9, 9)
    assert bias_map.tolist() == [[0, 3]]
    np.testing.assert_allclose(nom_inertia, np.diag([0.3, 0.2, 0.1]), atol=1e-14)


def test_augmented_ukf_predict_and_step(adcs_api: Any) -> None:
    mod = _estimator_module(adcs_api)
    cfg_sensors, step_sensors = _build_sensors(adcs_api)
    est = adcs_api.AugmentedAttitudeUKF(
        IDENTITY,
        np.array([0.1, -0.05, 0.02]),
        np.eye(12) * 0.05,
        1e-5,
        sensor_bias_psd=1e-7,
        estimate_external_torque=True,
        external_torque_psd=1e-9,
        inertia=np.diag([0.2, 0.15, 0.1]),
        alpha=0.5,
    )
    aug_state, aug_psd, aug_meta, bias_map, nom_inertia = est.build_augmented_config(
        sensors=cfg_sensors
    )
    q, w, p, accel_psd = est.prepare()

    q0, w0, aug0, p0 = mod.predict_augmented_ukf(
        q, w, aug_state, p, accel_psd, aug_psd, aug_meta, nom_inertia,
        np.zeros(3), np.zeros(3), np.full(3, np.nan), 0.0, alpha=0.5,
    )
    np.testing.assert_allclose(q0, q, atol=1e-14)
    np.testing.assert_allclose(w0, w, atol=1e-14)
    np.testing.assert_allclose(aug0, aug_state, atol=1e-14)
    np.testing.assert_allclose(p0, p0.T, atol=1e-14)

    q1, w1, aug1, p1 = mod.predict_augmented_ukf(
        q, w, aug_state, p, accel_psd, aug_psd, aug_meta, nom_inertia,
        np.zeros(3), np.zeros(3), np.full(3, np.nan), 0.1, alpha=0.5,
    )
    assert np.all(np.isfinite(q1)) and np.all(np.isfinite(w1))
    assert np.all(np.isfinite(aug1)) and np.all(np.isfinite(p1))
    np.testing.assert_allclose(np.linalg.norm(q1), 1.0, atol=1e-13)
    np.testing.assert_allclose(p1, p1.T, atol=1e-13)
    assert np.linalg.eigvalsh(p1).min() >= -1e-12

    readings = np.array([0.1, -0.05, 0.02, 1.0, 0.0, 0.0, 0.0])
    kwargs: dict[str, Any] = (
        {"references": np.array([[0.3, 0.2, 1.0], [0.4, 0.3, 1.0], [0.0, 0.0, 1.0]])}
        if _backend_name(adcs_api) == "python"
        else {}
    )
    q2, w2, aug2, p2 = mod.step_augmented_ukf(
        q1, w1, aug1, p1, accel_psd, aug_psd, aug_meta, bias_map, nom_inertia,
        np.zeros(3), np.zeros(3), 0.1, readings, step_sensors, alpha=0.5, **kwargs,
    )
    assert np.all(np.isfinite(q2)) and np.all(np.isfinite(w2))
    assert np.all(np.isfinite(aug2)) and np.all(np.isfinite(p2))
    np.testing.assert_allclose(np.linalg.norm(q2), 1.0, atol=1e-13)
    np.testing.assert_allclose(p2, p2.T, atol=1e-13)
    assert np.linalg.eigvalsh(p2).min() >= -1e-12


def test_augmented_ukf_validation(adcs_api: Any) -> None:
    mod = _estimator_module(adcs_api)
    with pytest.raises(ValueError):
        adcs_api.AugmentedAttitudeUKF(IDENTITY, np.zeros(3), np.eye(6), 1e-5, alpha=0.0)
    with pytest.raises(ValueError):
        adcs_api.AugmentedAttitudeUKF(IDENTITY, np.zeros(3), np.eye(6), 1e-5, kappa=-6.0)
    with pytest.raises(ValueError):
        adcs_api.AugmentedAttitudeUKF(IDENTITY, np.zeros(3), np.eye(6), 1e-5, estimate_inertia=True)
    with pytest.raises(ValueError):
        adcs_api.AugmentedAttitudeUKF(
            IDENTITY, np.zeros(3), np.eye(6), 1e-5, estimate_residual_dipole=True
        )

    est = adcs_api.AugmentedAttitudeUKF(IDENTITY, np.zeros(3), np.eye(6), 1e-5)
    aug_state, aug_psd, aug_meta, _, nom_inertia = est.build_augmented_config()
    q, w, p, accel_psd = est.prepare()
    with pytest.raises(ValueError):
        mod.predict_augmented_ukf(
            q, w, aug_state, p, accel_psd, aug_psd, aug_meta, nom_inertia,
            np.zeros(3), np.zeros(3), np.full(3, np.nan), -0.1,
        )


def _gyro_then_magnetometer(adcs_api: Any, field: np.ndarray) -> tuple[list[Any], Any, dict[str, Any]]:
    if _backend_name(adcs_api) == "cpp":
        s_cls = import_module(
            "GenADCS.backends.cpp.hardware.ADCS_subsystem.estimator.attitude_estimator._attitude_estimator"
        ).Sensor
        s_gyro = s_cls()
        s_gyro.code = 0
        s_gyro.offset = 0
        s_gyro.noise_cholesky = np.eye(3) * 1e-3
        s_mag = s_cls()
        s_mag.code = 1
        s_mag.offset = 3
        s_mag.noise_cholesky = np.eye(3) * 1e-7
        s_mag.reference = field
        return [s_gyro, s_mag], [s_gyro, s_mag], {}
    gyro = Gyroscope(np.zeros(3), IDENTITY, IDENTITY, 10.0, np.eye(3) * 1e-6, np.zeros(3))
    mag = Magnetometer(np.zeros(3), IDENTITY, IDENTITY, 1.0, np.eye(3) * 1e-14, np.zeros(3))
    step_sensors = prepare_sensors(
        cast(list[Sensor], [gyro, mag]),
        Environment(ephemeris=cast(EphemerisModel, object()), magnetic_field=IGRF14()),
    )
    references = np.vstack([field, [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    return [gyro, mag], step_sensors, {"references": references}


def test_augmented_ukf_dipole_torque_with_gyro_listed_first(adcs_api: Any) -> None:
    """The residual-dipole torque uses the inertial magnetic field, whatever sensor comes first.

    Reference: Euler's equation from rest, dw = J^-1 (m x B) dt to first order in dt.
    """
    mod = _estimator_module(adcs_api)
    inertia = np.diag([0.02, 0.03, 0.04])
    dipole = np.array([0.05, -0.02, 0.03])
    field = np.array([2.0e-5, -1.0e-5, 3.0e-5])
    dt = 1.0
    expected = np.linalg.solve(inertia, np.cross(dipole, field)) * dt
    est = adcs_api.AugmentedAttitudeUKF(
        IDENTITY,
        np.zeros(3),
        np.eye(9) * 1e-6,
        1e-12,
        estimate_residual_dipole=True,
        initial_residual_dipole=dipole,
        residual_dipole_psd=1e-12,
        inertia=inertia,
    )
    sensors, step_sensors, kwargs = _gyro_then_magnetometer(adcs_api, field)
    aug_state, aug_psd, aug_meta, bias_map, nom_inertia = est.build_augmented_config(
        sensors=sensors
    )
    q, w, p, accel_psd = est.prepare()
    _, w1, _, _ = mod.step_augmented_ukf(
        q, w, aug_state, p, accel_psd, aug_psd, aug_meta, bias_map, nom_inertia,
        np.zeros(3), np.zeros(3), dt, np.full(6, np.nan), step_sensors, **kwargs,
    )
    np.testing.assert_allclose(w1, expected, rtol=1e-3)
