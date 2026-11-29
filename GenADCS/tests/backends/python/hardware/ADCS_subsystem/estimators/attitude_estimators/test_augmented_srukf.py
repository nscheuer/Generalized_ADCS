from typing import cast

import numpy as np
import pytest

from GenADCS.backends.python.environment import Environment
from GenADCS.backends.python.environment.ephemeris import EphemerisModel
from GenADCS.backends.python.hardware.ADCS_subsystem.estimator.attitude_estimator import (
    AugmentedAttitudeSRUKF,
    predict_augmented_srukf,
    predict_augmented_ukf,
    step_augmented_srukf,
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


def test_augmented_srukf_init_and_build_config() -> None:
    gyro = Gyroscope(
        np.zeros(3), IDENTITY, IDENTITY, 10.0, np.eye(3) * 1e-6, np.zeros(3), estimate_bias=True
    )
    estimator = AugmentedAttitudeSRUKF(
        np.array([2.0, 0.0, 0.0, 0.0]),
        np.array([0.05, -0.02, 0.01]),
        np.eye(12) * 0.1,
        1e-5,
        sensor_bias_psd=1e-8,
        estimate_residual_dipole=True,
        initial_residual_dipole=np.array([0.02, -0.01, 0.03]),
        residual_dipole_psd=1e-7,
        alpha=0.5,
        beta=2.0,
        kappa=0.0,
    )
    np.testing.assert_allclose(estimator.quaternion, IDENTITY, atol=1e-15)

    aug_state, aug_psd, aug_meta, bias_map, _ = estimator.build_augmented_config(sensors=[gyro])
    assert aug_state.shape == (6,)
    assert aug_psd.shape == (6,)
    assert tuple(aug_meta) == (3, 0, 3, 1, 3, 0, 6, 6)
    assert bias_map.tolist() == [[0, 3]]


def test_augmented_srukf_predict_and_step_match_ukf() -> None:
    gyro = Gyroscope(
        np.zeros(3), IDENTITY, IDENTITY, 10.0, np.eye(3) * 1e-6, np.zeros(3), estimate_bias=True
    )
    tracker = AutonomousStarTracker(
        np.zeros(3), IDENTITY, IDENTITY, 10.0, np.eye(3) * 1e-6, np.zeros(3)
    )
    estimator = AugmentedAttitudeSRUKF(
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
    aug_state, aug_psd, aug_meta, bias_map, nom_inertia = estimator.build_augmented_config(
        sensors=[gyro, tracker]
    )
    q, w, p, accel_psd = estimator.prepare()

    q_sr, w_sr, aug_sr, p_sr = predict_augmented_srukf(
        q, w, aug_state, p, accel_psd, aug_psd, aug_meta, nom_inertia,
        np.zeros(3), np.zeros(3), np.full(3, np.nan), 0.1, alpha=0.5,
    )
    q_ukf, w_ukf, aug_ukf, p_ukf = predict_augmented_ukf(
        q, w, aug_state, p, accel_psd, aug_psd, aug_meta, nom_inertia,
        np.zeros(3), np.zeros(3), np.full(3, np.nan), 0.1, alpha=0.5,
    )
    np.testing.assert_allclose(q_sr, q_ukf, atol=1e-12)
    np.testing.assert_allclose(w_sr, w_ukf, atol=1e-12)
    np.testing.assert_allclose(aug_sr, aug_ukf, atol=1e-12)
    np.testing.assert_allclose(p_sr, p_ukf, atol=1e-12)
    np.testing.assert_allclose(np.linalg.norm(q_sr), 1.0, atol=1e-14)
    np.testing.assert_allclose(p_sr, p_sr.T, atol=1e-14)
    assert np.linalg.eigvalsh(p_sr).min() >= -1e-12

    config = prepare_sensors(
        cast(list[Sensor], [gyro, tracker]),
        Environment(ephemeris=cast(EphemerisModel, object())),
    )
    readings = np.concatenate([np.array([0.1, -0.05, 0.02]), rotation_vector_to_quaternion(np.array([0.01, 0.0, 0.0]))])
    refs = np.array([[0.3, 0.2, 1.0], [0.4, 0.3, 1.0], [0.0, 0.0, 1.0]])
    q_s, w_s, aug_s, p_s = step_augmented_srukf(
        q, w, aug_state, p, accel_psd, aug_psd, aug_meta, bias_map, nom_inertia,
        np.zeros(3), np.zeros(3), 0.1, readings, config, references=refs, alpha=0.5,
    )
    q_u, w_u, aug_u, p_u = step_augmented_ukf(
        q, w, aug_state, p, accel_psd, aug_psd, aug_meta, bias_map, nom_inertia,
        np.zeros(3), np.zeros(3), 0.1, readings, config, references=refs, alpha=0.5,
    )
    assert np.all(np.isfinite(q_s)) and np.all(np.isfinite(w_s))
    assert np.all(np.isfinite(aug_s)) and np.all(np.isfinite(p_s))
    np.testing.assert_allclose(np.linalg.norm(q_s), 1.0, atol=1e-14)
    np.testing.assert_allclose(p_s, p_s.T, atol=1e-14)
    assert np.linalg.eigvalsh(p_s).min() >= -1e-12
    np.testing.assert_allclose(q_s, q_u, atol=1e-10)
    np.testing.assert_allclose(w_s, w_u, atol=1e-10)
    np.testing.assert_allclose(aug_s, aug_u, atol=1e-10)
    np.testing.assert_allclose(p_s, p_u, atol=1e-10)


def test_augmented_srukf_validation() -> None:
    with pytest.raises(ValueError):
        AugmentedAttitudeSRUKF(IDENTITY, np.zeros(3), np.eye(6), 1e-5, alpha=0.0)
    with pytest.raises(ValueError):
        AugmentedAttitudeSRUKF(IDENTITY, np.zeros(3), np.eye(6), 1e-5, kappa=-6.0)
    with pytest.raises(ValueError):
        AugmentedAttitudeSRUKF(IDENTITY, np.zeros(3), np.eye(6), 1e-5, estimate_inertia=True)

    est = AugmentedAttitudeSRUKF(IDENTITY, np.zeros(3), np.eye(6), 1e-5)
    aug_state, aug_psd, aug_meta, _, nom_inertia = est.build_augmented_config()
    q, w, p, accel_psd = est.prepare()
    with pytest.raises(ValueError):
        predict_augmented_srukf(
            q, w, aug_state, p, accel_psd, aug_psd, aug_meta, nom_inertia,
            np.zeros(3), np.zeros(3), np.full(3, np.nan), -0.1,
        )
