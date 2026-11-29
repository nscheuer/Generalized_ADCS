from typing import cast

import numpy as np
import pytest

from GenADCS.backends.python.environment import Environment
from GenADCS.backends.python.environment.ephemeris import EphemerisModel
from GenADCS.backends.python.hardware.ADCS_subsystem.estimator.attitude_estimator import (
    AugmentedAttitudeUKF,
    predict_augmented_ukf,
    step_augmented_ukf,
)
from GenADCS.backends.python.hardware.ADCS_subsystem.sensors import (
    AutonomousStarTracker,
    Gyroscope,
    Sensor,
)
from GenADCS.backends.python.hardware.ADCS_subsystem.sensors.sensor_sampling import (
    prepare_sensors,
)
from GenADCS.backends.python.helpers.math.rotations.quaternion.interpolation import (
    rotation_vector_to_quaternion,
)

IDENTITY = np.array([1.0, 0.0, 0.0, 0.0])


def test_augmented_ukf_init_and_build_config() -> None:
    gyro = Gyroscope(
        np.zeros(3), IDENTITY, IDENTITY, 10.0, np.eye(3) * 1e-6, np.zeros(3), estimate_bias=True
    )
    estimator = AugmentedAttitudeUKF(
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
    np.testing.assert_allclose(estimator.quaternion, IDENTITY, atol=1e-15)
    assert estimator.alpha == 0.5

    aug_state, aug_psd, aug_meta, bias_map, nom_inertia = estimator.build_augmented_config(
        sensors=[gyro], satellite_inertia=np.diag([0.3, 0.2, 0.1])
    )
    assert aug_state.shape == (9,)
    assert aug_psd.shape == (9,)
    assert tuple(aug_meta) == (3, 1, 3, 0, 9, 0, 9, 9)
    assert bias_map.tolist() == [[0, 3]]
    np.testing.assert_allclose(nom_inertia, np.diag([0.3, 0.2, 0.1]))


def test_augmented_ukf_predict_and_step() -> None:
    gyro = Gyroscope(
        np.zeros(3), IDENTITY, IDENTITY, 10.0, np.eye(3) * 1e-6, np.zeros(3), estimate_bias=True
    )
    tracker = AutonomousStarTracker(
        np.zeros(3), IDENTITY, IDENTITY, 10.0, np.eye(3) * 1e-6, np.zeros(3)
    )
    estimator = AugmentedAttitudeUKF(
        IDENTITY,
        np.array([0.1, -0.05, 0.02]),
        np.eye(12) * 0.05,
        1e-5,
        sensor_bias_psd=1e-7,
        estimate_external_torque=True,
        external_torque_psd=1e-9,
        inertia=np.diag([0.2, 0.15, 0.1]),
    )
    aug_state, aug_psd, aug_meta, bias_map, nom_inertia = estimator.build_augmented_config(
        sensors=[gyro, tracker]
    )
    q, w, p, accel_psd = estimator.prepare()

    q0, w0, aug0, p0 = predict_augmented_ukf(
        q, w, aug_state, p, accel_psd, aug_psd, aug_meta, nom_inertia,
        np.zeros(3), np.zeros(3), np.full(3, np.nan), 0.0,
    )
    np.testing.assert_allclose(q0, q)
    np.testing.assert_allclose(w0, w)
    np.testing.assert_allclose(aug0, aug_state)
    np.testing.assert_allclose(p0, p0.T, atol=1e-14)

    q_pred, w_pred, aug_pred, p_pred = predict_augmented_ukf(
        q, w, aug_state, p, accel_psd, aug_psd, aug_meta, nom_inertia,
        np.zeros(3), np.zeros(3), np.full(3, np.nan), 0.1,
    )
    assert np.all(np.isfinite(q_pred)) and np.all(np.isfinite(w_pred))
    assert np.all(np.isfinite(aug_pred)) and np.all(np.isfinite(p_pred))
    np.testing.assert_allclose(np.linalg.norm(q_pred), 1.0, atol=1e-14)
    np.testing.assert_allclose(p_pred, p_pred.T, atol=1e-14)
    assert np.linalg.eigvalsh(p_pred).min() >= -1e-12

    config = prepare_sensors(
        cast(list[Sensor], [gyro, tracker]),
        Environment(ephemeris=cast(EphemerisModel, object())),
    )
    readings = np.concatenate([np.array([0.1, -0.05, 0.02]), rotation_vector_to_quaternion(np.array([0.01, 0.0, 0.0]))])
    refs = np.array([[0.3, 0.2, 1.0], [0.4, 0.3, 1.0], [0.0, 0.0, 1.0]])
    for _ in range(2):
        q, w, aug_state, p = step_augmented_ukf(
            q, w, aug_state, p, accel_psd, aug_psd, aug_meta, bias_map, nom_inertia,
            np.zeros(3), np.zeros(3), 0.1, readings, config, references=refs,
        )
    assert np.all(np.isfinite(q)) and np.all(np.isfinite(w))
    assert np.all(np.isfinite(aug_state)) and np.all(np.isfinite(p))
    np.testing.assert_allclose(np.linalg.norm(q), 1.0, atol=1e-14)
    np.testing.assert_allclose(p, p.T, atol=1e-14)
    assert np.linalg.eigvalsh(p).min() >= -1e-12


def test_augmented_ukf_validation() -> None:
    with pytest.raises(ValueError):
        AugmentedAttitudeUKF(IDENTITY, np.zeros(3), np.eye(6), 1e-5, alpha=0.0)
    with pytest.raises(ValueError):
        AugmentedAttitudeUKF(IDENTITY, np.zeros(3), np.eye(6), 1e-5, beta=np.nan)
    with pytest.raises(ValueError):
        AugmentedAttitudeUKF(IDENTITY, np.zeros(3), np.eye(6), 1e-5, kappa=-6.0)
    with pytest.raises(ValueError):
        AugmentedAttitudeUKF(IDENTITY, np.zeros(3), np.eye(6), 1e-5, estimate_inertia=True)
    with pytest.raises(ValueError):
        AugmentedAttitudeUKF(IDENTITY, np.zeros(3), np.eye(6), 1e-5, estimate_residual_dipole=True)

    est = AugmentedAttitudeUKF(IDENTITY, np.zeros(3), np.eye(6), 1e-5)
    aug_state, aug_psd, aug_meta, _, nom_inertia = est.build_augmented_config()
    q, w, p, accel_psd = est.prepare()
    with pytest.raises(ValueError):
        predict_augmented_ukf(
            q, w, aug_state, p, accel_psd, aug_psd, aug_meta, nom_inertia,
            np.zeros(3), np.zeros(3), np.full(3, np.nan), -0.1,
        )
