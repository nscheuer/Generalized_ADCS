from typing import cast

import numpy as np
import pytest

from GenADCS.backends.python.config import DynamicsConfig
from GenADCS.backends.python.environment import DE421, Earth, Environment
from GenADCS.backends.python.environment.ephemeris import EphemerisModel
from GenADCS.backends.python.hardware import Satellite, SatelliteGeometry
from GenADCS.backends.python.hardware.ADCS_subsystem import ADCSSubsystem
from GenADCS.backends.python.hardware.ADCS_subsystem.estimator.attitude_estimator import (
    AugmentedAttitudeMEKF,
    correct_augmented,
    predict_augmented,
    step_augmented,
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
from GenADCS.backends.python.propagation import CoupledRK4Propagator
from GenADCS.backends.python.simulate import ResultsFormat, simulate
from GenADCS.backends.python.solver import CoupledSolver
from GenADCS.backends.python.state import AttitudeState, OrbitalState, State

IDENTITY = np.array([1.0, 0.0, 0.0, 0.0])


def test_augmented_mekf_init_and_build_config() -> None:
    gyro = Gyroscope(
        np.zeros(3), IDENTITY, IDENTITY, 10.0, np.eye(3) * 1e-6, np.zeros(3), estimate_bias=True
    )
    tracker = AutonomousStarTracker(
        np.zeros(3), IDENTITY, IDENTITY, 10.0, np.eye(3) * 1e-6, np.zeros(3)
    )
    # 6 physical + 3 gyro bias + 6 inertia + 3 dipole + 3 torque = 21
    cov = np.eye(21) * 0.1
    estimator = AugmentedAttitudeMEKF(
        np.array([2.0, 0.0, 0.0, 0.0]),
        np.array([0.05, -0.02, 0.01]),
        cov,
        1e-5,
        sensor_bias_psd=1e-8,
        initial_sensor_bias=np.array([0.01, -0.01, 0.02]),
        estimate_inertia=True,
        initial_inertia=np.diag([0.2, 0.15, 0.1]),
        inertia_psd=1e-9,
        estimate_residual_dipole=True,
        initial_residual_dipole=np.array([0.01, 0.0, -0.01]),
        residual_dipole_psd=1e-7,
        estimate_external_torque=True,
        initial_external_torque=np.array([1e-5, -2e-5, 3e-5]),
        external_torque_psd=1e-10,
    )
    np.testing.assert_allclose(estimator.quaternion, IDENTITY, atol=1e-15)

    aug_state, aug_psd, aug_meta, sensor_bias_map, nom_inertia = estimator.build_augmented_config(
        sensors=[gyro, tracker], satellite_inertia=np.diag([0.3, 0.2, 0.1])
    )
    assert aug_state.shape == (15,)
    assert aug_psd.shape == (15,)
    assert tuple(aug_meta) == (3, 1, 3, 1, 9, 1, 12, 15)
    assert sensor_bias_map.tolist() == [[0, 3], [-1, -1]]
    np.testing.assert_allclose(nom_inertia, np.diag([0.3, 0.2, 0.1]))
    np.testing.assert_allclose(aug_state[:3], [0.01, -0.01, 0.02])
    np.testing.assert_allclose(aug_state[3:9], [0.2, 0.15, 0.1, 0.0, 0.0, 0.0])
    np.testing.assert_allclose(aug_state[9:12], [0.01, 0.0, -0.01])
    np.testing.assert_allclose(aug_state[12:15], [1e-5, -2e-5, 3e-5])


def test_augmented_mekf_predict_correct_and_step() -> None:
    gyro = Gyroscope(
        np.zeros(3), IDENTITY, IDENTITY, 10.0, np.eye(3) * 1e-6, np.zeros(3), estimate_bias=True
    )
    tracker = AutonomousStarTracker(
        np.zeros(3), IDENTITY, IDENTITY, 10.0, np.eye(3) * 1e-6, np.zeros(3)
    )
    estimator = AugmentedAttitudeMEKF(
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

    # dt == 0.0 returns copy with symmetric covariance
    q0, w0, aug0, p0 = predict_augmented(
        q, w, aug_state, p, accel_psd, aug_psd, aug_meta, nom_inertia,
        np.zeros(3), np.zeros(3), np.full(3, np.nan), 0.0,
    )
    np.testing.assert_allclose(q0, q)
    np.testing.assert_allclose(w0, w)
    np.testing.assert_allclose(aug0, aug_state)
    np.testing.assert_allclose(p0, p0.T, atol=1e-14)

    # Dynamic predict (dt > 0)
    q_pred, w_pred, aug_pred, p_pred = predict_augmented(
        q, w, aug_state, p, accel_psd, aug_psd, aug_meta, nom_inertia,
        np.zeros(3), np.zeros(3), np.full(3, np.nan), 0.1,
    )
    assert np.all(np.isfinite(q_pred)) and np.all(np.isfinite(w_pred))
    assert np.all(np.isfinite(aug_pred)) and np.all(np.isfinite(p_pred))
    np.testing.assert_allclose(np.linalg.norm(q_pred), 1.0, atol=1e-14)
    np.testing.assert_allclose(p_pred, p_pred.T, atol=1e-14)
    assert np.linalg.eigvalsh(p_pred).min() >= -1e-12

    # Direct correct_augmented
    h = np.zeros((3, 12))
    h[:, :3] = np.eye(3)
    q_cor, w_cor, aug_cor, p_cor = correct_augmented(
        q_pred, w_pred, aug_pred, p_pred, np.array([0.01, -0.01, 0.005]), h, np.eye(3) * 1e-5
    )
    np.testing.assert_allclose(np.linalg.norm(q_cor), 1.0, atol=1e-14)
    np.testing.assert_allclose(p_cor, p_cor.T, atol=1e-14)
    assert np.linalg.eigvalsh(p_cor).min() >= -1e-12
    assert np.all(np.isfinite(w_cor)) and np.all(np.isfinite(aug_cor))

    # 2-step sensor fusion via step_augmented
    config = prepare_sensors(
        cast(list[Sensor], [gyro, tracker]),
        Environment(ephemeris=cast(EphemerisModel, object())),
    )
    readings = np.concatenate([np.array([0.1, -0.05, 0.02]), rotation_vector_to_quaternion(np.array([0.01, 0.0, 0.0]))])
    for _ in range(2):
        q, w, aug_state, p = step_augmented(
            q, w, aug_state, p, accel_psd, aug_psd, aug_meta, bias_map, nom_inertia,
            np.zeros(3), np.zeros(3), 0.1, readings, config,
        )
    assert np.all(np.isfinite(q)) and np.all(np.isfinite(w))
    assert np.all(np.isfinite(aug_state)) and np.all(np.isfinite(p))
    np.testing.assert_allclose(np.linalg.norm(q), 1.0, atol=1e-14)
    np.testing.assert_allclose(p, p.T, atol=1e-14)
    assert np.linalg.eigvalsh(p).min() >= -1e-12


def test_augmented_mekf_validation() -> None:
    with pytest.raises(ValueError):
        AugmentedAttitudeMEKF(IDENTITY, np.zeros(3), np.eye(6), 1e-5, estimate_inertia=True)
    with pytest.raises(ValueError):
        AugmentedAttitudeMEKF(
            IDENTITY, np.zeros(3), np.eye(12), 1e-5,
            estimate_inertia=True, initial_inertia=np.ones(4),
        )
    with pytest.raises(ValueError):
        AugmentedAttitudeMEKF(
            IDENTITY, np.zeros(3), np.eye(6), 1e-5, estimate_external_torque=True
        )
    with pytest.raises(ValueError):
        AugmentedAttitudeMEKF(
            IDENTITY, np.zeros(3), np.eye(9), 1e-5,
            estimate_residual_dipole=True, initial_residual_dipole=np.zeros(2),
        )

    gyro = Gyroscope(
        np.zeros(3), IDENTITY, IDENTITY, 10.0, np.eye(3) * 1e-6, np.zeros(3), estimate_bias=True
    )
    est = AugmentedAttitudeMEKF(IDENTITY, np.zeros(3), np.eye(6), 1e-5)
    with pytest.raises(ValueError):
        est.build_augmented_config(sensors=[gyro])

    est_bias = AugmentedAttitudeMEKF(
        IDENTITY, np.zeros(3), np.eye(9), 1e-5, initial_sensor_bias=np.zeros(2)
    )
    with pytest.raises(ValueError):
        est_bias.build_augmented_config(sensors=[gyro])

    est_ok = AugmentedAttitudeMEKF(IDENTITY, np.zeros(3), np.eye(6), 1e-5)
    aug_state, aug_psd, aug_meta, _, nom_inertia = est_ok.build_augmented_config()
    q, w, p, accel_psd = est_ok.prepare()
    with pytest.raises(ValueError):
        predict_augmented(
            q, w, aug_state, p, accel_psd, aug_psd, aug_meta, nom_inertia,
            np.zeros(3), np.zeros(3), np.full(3, np.nan), -0.1,
        )


def test_missing_augmented_block_error_names_the_block() -> None:
    """Asking for an augmented field the filter does not estimate names the missing option."""
    estimator = AugmentedAttitudeMEKF(
        IDENTITY, np.zeros(3), np.eye(9) * 0.05, 1e-8,
        estimate_external_torque=True, external_torque_psd=1e-10,
    )
    satellite = Satellite(
        SatelliteGeometry(10.0, np.diag([1.0, 1.2, 1.5]), []),
        ADCSSubsystem(
            sensors=[Gyroscope(np.zeros(3), IDENTITY, IDENTITY, 10.0, np.eye(3) * 1e-12, np.zeros(3))],
            estimator=estimator,
        ),
    )
    state = State(
        AttitudeState(IDENTITY, np.array([0.01, -0.02, 0.03])),
        OrbitalState.from_cartesian((6_878_137.0, 0.0, 0.0), (0.0, 7_612.6, 0.0), 2_461_000.5),
    )
    with pytest.raises(
        ValueError,
        match="estimated_inertia requires an augmented estimator with estimate_inertia=True",
    ):
        simulate(
            satellite,
            Environment(planetary_body=Earth(), ephemeris=DE421()),
            DynamicsConfig(forces=[], torques=[]),
            state,
            CoupledSolver(CoupledRK4Propagator(dt=0.25), tf=0.5),
            backend="Python",
            resultsformat=ResultsFormat(estimated_attitude=True, estimated_inertia=True),
            seed=7,
        )
