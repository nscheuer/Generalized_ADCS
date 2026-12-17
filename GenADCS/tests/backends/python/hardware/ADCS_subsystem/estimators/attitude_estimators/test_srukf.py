from typing import cast

import numpy as np
import pytest

from GenADCS.backends.python.config import DynamicsConfig
from GenADCS.backends.python.environment import DE421, IGRF14, Earth, Environment
from GenADCS.backends.python.environment.ephemeris import EphemerisModel
from GenADCS.backends.python.hardware import Satellite, SatelliteGeometry
from GenADCS.backends.python.hardware.ADCS_subsystem import ADCSSubsystem
from GenADCS.backends.python.hardware.ADCS_subsystem.estimator import (
    AttitudeSequentialSRUKF,
)
from GenADCS.backends.python.hardware.ADCS_subsystem.estimator.attitude_estimator.attitude_sequential_srukf import (
    predict,
    step,
)
from GenADCS.backends.python.hardware.ADCS_subsystem.estimator.attitude_estimator.attitude_sequential_ukf import (
    predict as ukf_predict,
    step as ukf_step,
)
from GenADCS.backends.python.hardware.ADCS_subsystem.estimator.attitude_estimator.direction_updates import (
    measurement,
)
from GenADCS.backends.python.hardware.ADCS_subsystem.sensors import (
    AutonomousStarTracker,
    CoarseSunSensor,
    FineEarthSensor,
    FineSunSensor,
    Gyroscope,
    Magnetometer,
    Sensor,
)
from GenADCS.backends.python.hardware.ADCS_subsystem.sensors.sensor_sampling import (
    prepare_sensors,
)
from GenADCS.backends.python.helpers.math.rotations.quaternion.conversions import (
    quaternion_to_dcm,
)
from GenADCS.backends.python.helpers.math.rotations.quaternion.interpolation import (
    rotation_vector_to_quaternion,
)
from GenADCS.backends.python.propagation import CoupledRK4Propagator
from GenADCS.backends.python.simulate import ResultsFormat, simulate
from GenADCS.backends.python.solver import CoupledSolver
from GenADCS.backends.python.state import AttitudeState, OrbitalState, State

IDENTITY = np.array([1.0, 0.0, 0.0, 0.0])


def test_srukf_constructor_validates_state_and_hyperparameters() -> None:
    q_unnormalized = np.array([2.0, 0.0, 0.0, 0.0])
    w = np.array([0.1, -0.2, 0.3])
    p = np.eye(6) * 0.1
    estimator = AttitudeSequentialSRUKF(
        q_unnormalized,
        w,
        p,
        1e-5,
        alpha=0.5,
        beta=2.0,
        kappa=0.0,
        record=("estimated_rate",),
    )

    assert estimator.COVARIANCE_SIZE == 6
    np.testing.assert_allclose(estimator.quaternion, IDENTITY, atol=1e-15)
    np.testing.assert_allclose(estimator.rate, w)
    np.testing.assert_allclose(estimator.covariance, p)
    np.testing.assert_allclose(estimator.acceleration_psd, np.eye(3) * 1e-5)
    assert estimator.alpha == 0.5
    assert estimator.beta == 2.0
    assert estimator.kappa == 0.0
    assert estimator.record == frozenset({"estimated_rate"})

    with pytest.raises(ValueError):
        AttitudeSequentialSRUKF(IDENTITY, w, np.eye(7), 1e-5)
    with pytest.raises(ValueError):
        AttitudeSequentialSRUKF(IDENTITY, w, p, 1e-5, alpha=0.0)
    with pytest.raises(ValueError):
        AttitudeSequentialSRUKF(IDENTITY, w, p, 1e-5, beta=np.nan)
    with pytest.raises(ValueError):
        AttitudeSequentialSRUKF(IDENTITY, w, p, 1e-5, kappa=-6.0)


def test_srukf_prediction_matches_ukf_with_positive_and_negative_w0() -> None:
    q0 = rotation_vector_to_quaternion(np.array([0.05, -0.03, 0.02]))
    w = np.array([0.2, -0.1, 0.05])
    p0 = np.eye(6) * 1e-2
    psd = np.diag([1e-5, 2e-5, 1.5e-5])

    for alpha in (1.0, 0.5):
        q_sr, w_sr, p_sr = predict(q0, w, p0, psd, 0.5, alpha=alpha, beta=2.0, kappa=0.0)
        q_ukf, w_ukf, p_ukf = ukf_predict(q0, w, p0, psd, 0.5, alpha=alpha, beta=2.0, kappa=0.0)
        np.testing.assert_allclose(q_sr, q_ukf, atol=1e-12)
        np.testing.assert_allclose(w_sr, w_ukf, atol=1e-12)
        np.testing.assert_allclose(p_sr, p_ukf, atol=1e-12)
        assert np.linalg.eigvalsh(p_sr).min() >= -1e-12

    with pytest.raises(ValueError):
        predict(IDENTITY, w, p0, psd, -0.1)


def _wide_attitude_prior(variance: float) -> np.ndarray:
    # Attitude sigma above 58.6 deg (the sigma-spread limit at alpha = 1),
    # correlated 0.5 with the x rate.
    p = np.diag([variance] * 3 + [1e-2] * 3)
    p[0, 3] = p[3, 0] = 0.05 * np.sqrt(variance)
    return p


@pytest.mark.parametrize("variance", [2.0, 4.0, 9.0])
def test_srukf_zero_dt_prediction_keeps_wide_attitude_covariance(variance: float) -> None:
    # With dt = 0 and no process noise the exact prediction is the prior itself.
    p0 = _wide_attitude_prior(variance)
    for alpha in (1.0, 0.5):
        q1, w1, p1 = predict(IDENTITY, np.zeros(3), p0, np.zeros((3, 3)), 0.0, alpha=alpha)
        np.testing.assert_allclose(q1, IDENTITY, atol=1e-12)
        np.testing.assert_allclose(w1, np.zeros(3), atol=1e-12)
        np.testing.assert_allclose(p1, p0, atol=1e-10 * variance)


def test_srukf_star_tracker_update_from_wide_prior_is_the_linear_update() -> None:
    # A star tracker reads the rotation-vector error directly. For a reading
    # equal to the estimate the exact update is the linear Kalman one,
    # P - P H^T (H P H^T + R)^-1 H P with H = [I 0], and there is no reset.
    sigma = 1e-2
    p0 = _wide_attitude_prior(4.0)
    tracker = AutonomousStarTracker(
        np.zeros(3), IDENTITY, IDENTITY, 10.0, np.eye(3) * sigma**2, np.zeros(3)
    )
    config = prepare_sensors(
        cast(list[Sensor], [tracker]),
        Environment(ephemeris=cast(EphemerisModel, object())),
    )
    q1, _, p1 = step(IDENTITY, np.zeros(3), p0, np.zeros((3, 3)), 0.0, IDENTITY.copy(), config)
    expected = p0 - p0[:, :3] @ np.linalg.solve(p0[:3, :3] + np.eye(3) * sigma**2, p0[:3, :])
    np.testing.assert_allclose(q1, IDENTITY, atol=1e-12)
    np.testing.assert_allclose(p1, expected, atol=1e-12)


def test_srukf_step_consumes_all_attitude_sensors_and_matches_ukf() -> None:
    q_true = rotation_vector_to_quaternion(np.array([0.05, -0.03, 0.04]))
    w_true = np.array([0.02, -0.015, 0.01])
    refs = np.array([[0.3, 0.2, 1.0], [0.4, 0.3, 1.0], [0.0, 0.0, 1.0]])

    sensors: list[Sensor] = [
        Gyroscope(np.zeros(3), IDENTITY, IDENTITY, 10.0, np.eye(3) * 1e-6, np.zeros(3)),
        Magnetometer(np.zeros(3), IDENTITY, IDENTITY, 10.0, np.eye(3) * 1e-5, np.zeros(3)),
        AutonomousStarTracker(np.zeros(3), IDENTITY, IDENTITY, 10.0, np.eye(3) * 1e-6, np.zeros(3)),
        CoarseSunSensor(
            np.zeros(3), IDENTITY, IDENTITY, np.array([0.0, 0.0, 1.0]),
            1.0, 1.0, 1e-5, 0.0, np.deg2rad(85.0),
        ),
        FineSunSensor(
            np.zeros(3), IDENTITY, IDENTITY, np.eye(2) * 1e-5, np.zeros(2), np.deg2rad([60.0, 60.0])
        ),
        FineEarthSensor(
            np.zeros(3), IDENTITY, IDENTITY, np.eye(2) * 1e-5, np.zeros(2), np.deg2rad([60.0, 60.0])
        ),
    ]
    config = prepare_sensors(
        sensors,
        Environment(ephemeris=cast(EphemerisModel, object()), magnetic_field=IGRF14()),
    )

    readings = np.empty(15)
    readings[0:3] = w_true
    readings[3:6] = measurement(q_true, 1, config, refs)
    readings[6:10] = q_true
    readings[10:11] = measurement(q_true, 3, config, refs)
    readings[11:13] = measurement(q_true, 4, config, refs)
    readings[13:15] = measurement(q_true, 5, config, refs)

    q_est = rotation_vector_to_quaternion(np.array([-0.04, 0.05, -0.02]))
    w_est = np.array([-0.05, 0.04, -0.03])
    p_est = np.eye(6) * 0.05
    diag_sr = np.full(53, np.nan)
    diag_ukf = np.full(53, np.nan)
    flags = 4 | 8 | 16 | 32 | 64 | 128 | 256 | 512

    q_sr, w_sr, p_sr = step(
        q_est, w_est, p_est, np.eye(3) * 1e-7, 0.0, readings, config,
        flags=flags, truth_q=q_true, truth_w=w_true, diagnostics=diag_sr, references=refs,
    )
    q_ukf, w_ukf, p_ukf = ukf_step(
        q_est, w_est, p_est, np.eye(3) * 1e-7, 0.0, readings, config,
        flags=flags, truth_q=q_true, truth_w=w_true, diagnostics=diag_ukf, references=refs,
    )

    err_before = np.linalg.norm(quaternion_to_dcm(q_est) - quaternion_to_dcm(q_true))
    err_after = np.linalg.norm(quaternion_to_dcm(q_sr) - quaternion_to_dcm(q_true))
    assert err_after < err_before * 0.1
    np.testing.assert_allclose(q_sr, q_ukf, atol=1e-10)
    np.testing.assert_allclose(w_sr, w_ukf, atol=1e-10)
    np.testing.assert_allclose(p_sr, p_ukf, atol=1e-10)
    assert np.isfinite(diag_sr[12])
    assert np.isfinite(diag_sr[13])
    assert np.all(np.isfinite(diag_sr[35:53]))


def test_srukf_runs_in_coupled_simulation() -> None:
    sensors: list[Sensor] = [
        Gyroscope(np.zeros(3), IDENTITY, IDENTITY, 10.0, np.eye(3) * 1e-8, np.zeros(3)),
        AutonomousStarTracker(np.zeros(3), IDENTITY, IDENTITY, 10.0, np.eye(3) * 1e-6, np.zeros(3)),
    ]
    estimator = AttitudeSequentialSRUKF(
        rotation_vector_to_quaternion(np.array([0.05, -0.04, 0.03])),
        np.array([0.01, -0.02, 0.015]),
        np.eye(6) * 1e-2,
        1e-8,
    )
    satellite = Satellite(
        SatelliteGeometry(12.0, np.diag([0.13, 0.10, 0.05]), []),
        ADCSSubsystem(sensors=sensors, estimator=estimator),
    )
    state = State(
        AttitudeState(IDENTITY, np.array([0.01, -0.015, 0.02])),
        OrbitalState.from_cartesian(
            (6_878_137.0, 0.0, 0.0), (0.0, 7_612.6, 0.0), 2_461_000.5
        ),
    )
    solver = CoupledSolver(CoupledRK4Propagator(dt=0.25), tf=2.0)
    result = simulate(
        satellite,
        Environment(planetary_body=Earth(), ephemeris=DE421()),
        DynamicsConfig(forces=[], torques=[]),
        state,
        solver,
        backend="Python",
        resultsformat=ResultsFormat(
            estimated_attitude=True,
            estimated_rate=True,
            estimated_covariance=True,
            normalized_estimation_error_squared=True,
        ),
        seed=7,
    )
    rows = result.satellites["sat_000"]
    assert np.all(np.isfinite(rows.fields["estimated_attitude"]))
    assert np.all(np.isfinite(rows.fields["estimated_rate"]))
    assert rows.fields["estimated_covariance"].shape[1:] == (36,)
    assert np.all(np.isfinite(rows.fields["normalized_estimation_error_squared"]))


# One tick from a wide prior: sigma points reach 118 deg (Sun) and 77 deg (Earth)
# off boresight, outside the +-60 deg fields of view. Expected values come from an
# independent numpy UKF (textbook scaled unscented transform on the plain atan2
# angle model), not from any GenADCS backend.
WIDE_FOV = np.deg2rad([60.0, 60.0])
WIDE_FES_MOUNT = np.array([0.7071067811865476, 0.0, -0.7071067811865475, 0.0])
WIDE_SUN = np.array([0.282216260515, 0.188144173677, 0.940720868384])
WIDE_NADIR = np.array([0.960030721475, -0.240007680369, 0.144004608221])
WIDE_Q0 = np.array([0.986159102054, -0.124427058713, 0.0867680470827, -0.0669286074935])
WIDE_W0 = np.array([0.01, -0.02, 0.005])
WIDE_P0 = np.diag([0.25, 0.25, 0.25, 1e-4, 1e-4, 1e-4])
WIDE_READINGS = np.array([0.201171, 0.157416, -0.215663, -0.196876])
WIDE_Q_REF = np.array([0.999245334269, -0.0388094642009, -0.0013624890341, 0.000855017320248])
WIDE_W_REF = np.array([0.00992688176811, -0.0199234265256, 0.0049407856705])
WIDE_P_REF = np.array(
    [
        [
            0.0659937892881, -0.00140022725783, 0.0134183954085,
            -2.67375697591e-05, 2.11528106564e-06, -3.15470644055e-06,
        ],
        [
            -0.00140022725783, 0.0151397991706, -0.0070067173922,
            3.81628595038e-07, -5.84354144042e-06, 3.26487955263e-06,
        ],
        [
            0.0134183954085, -0.0070067173922, 0.0144963389347,
            -5.67013023573e-06, 2.72849984422e-06, -5.56000061599e-06,
        ],
        [
            -2.67375697591e-05, 3.81628595038e-07, -5.67013023573e-06,
            9.99808598879e-05, -7.74957803288e-10, 1.36462149663e-09,
        ],
        [
            2.11528106564e-06, -5.84354144042e-06, 2.72849984422e-06,
            -7.74957803288e-10, 9.99723145224e-05, -1.2160182754e-09,
        ],
        [
            -3.15470644055e-06, 3.26487955263e-06, -5.56000061599e-06,
            1.36462149663e-09, -1.2160182754e-09, 9.99722336156e-05,
        ],
    ]
)

# The same tick with ``fine_sensor_underweighting``. A numpy filter (no GenADCS
# code) adds to each fine sensor's R the cross terms of (1/2) tr(H_a P H_b P),
# from second differences of the atan2 angles half-way between its own sigma
# points; here tr(R + B) / tr(R) is 2.2e4 (Sun) and 1.8e3 (Earth).
WIDE_UNDERWEIGHTED_Q_REF = np.array([0.998970939247, -0.0453125246459, -0.000841656883151, -0.00176897269525])
WIDE_UNDERWEIGHTED_W_REF = np.array([0.0099322390671, -0.0199239779408, 0.00494249291224])
WIDE_UNDERWEIGHTED_P_REF = np.array(
    [
        [
            0.0785543632304, 0.0023690442545, 0.0173683569197,
            -3.19838743723e-05, 8.25529551221e-07, -4.19748684181e-06,
        ],
        [
            0.0023690442545, 0.0235476658829, -0.00540934835285,
            -1.39751125472e-06, -9.14900974804e-06, 2.98435423719e-06,
        ],
        [
            0.0173683569197, -0.00540934835285, 0.0179562887824,
            -7.41120087255e-06, 2.12844578656e-06, -6.7410813146e-06,
        ],
        [
            -3.19838743723e-05, -1.39751125472e-06, -7.41120087255e-06,
            9.99830597977e-05, -1.53011126288e-10, 1.8303821711e-09,
        ],
        [
            8.25529551221e-07, -9.14900974804e-06, 2.12844578656e-06,
            -1.53011126288e-10, 9.9973617019e-05, -1.11100219079e-09,
        ],
        [
            -4.19748684181e-06, 2.98435423719e-06, -6.7410813146e-06,
            1.8303821711e-09, -1.11100219079e-09, 9.99726529924e-05,
        ],
    ]
)

# From a 1 mrad attitude prior (10 mrad after the prediction) the same numpy
# filter computes the cross terms from a numerical Hessian of the angles at the
# estimate, B_ab = sum_(i<j) (C^T H_a C)_ij (C^T H_b C)_ij. The update without
# underweighting is 9e-6 away in the quaternion.
SMALL_UNDERWEIGHTED_Q_REF = np.array([0.999449586312, 0.0154173703082, -0.0262229585777, 0.0132357680574])
SMALL_UNDERWEIGHTED_W_REF = np.array([-0.277511166945, 0.223745064578, -0.163204739101])
SMALL_UNDERWEIGHTED_P_REF = np.array(
    [
        [
            1.32042408631e-06, 4.12128421959e-07, 1.28899741611e-06,
            -1.48899244869e-06, -4.49039001054e-07, -1.0606398107e-06,
        ],
        [
            4.12128421959e-07, 9.21981265524e-07, 6.53532954376e-07,
            -5.58518788122e-07, -9.50270713875e-07, -4.67929468077e-07,
        ],
        [
            1.28899741611e-06, 6.53532954376e-07, 3.4276882374e-06,
            -1.73630496113e-06, -9.60998093073e-07, -3.12754269031e-06,
        ],
        [
            -1.48899244869e-06, -5.58518788122e-07, -1.73630496113e-06,
            2.71430906722e-06, 6.3436490234e-07, 1.46030923412e-06,
        ],
        [
            -4.49039001054e-07, -9.50270713875e-07, -9.60998093073e-07,
            6.3436490234e-07, 2.00731159363e-06, 7.61379154414e-07,
        ],
        [
            -1.0606398107e-06, -4.67929468077e-07, -3.12754269031e-06,
            1.46030923412e-06, 7.61379154414e-07, 3.87767803028e-06,
        ],
    ]
)
SMALL_P0 = np.diag([1e-6, 1e-6, 1e-6, 1e-4, 1e-4, 1e-4])


def test_srukf_fuses_fine_sensor_readings_when_sigma_points_leave_fov() -> None:
    sensors: list[Sensor] = [
        FineSunSensor(
            np.zeros(3), IDENTITY, IDENTITY, np.eye(2) * 1e-6, np.array([0.002, -0.001]), WIDE_FOV
        ),
        FineEarthSensor(
            np.zeros(3), WIDE_FES_MOUNT, IDENTITY, np.eye(2) * 4e-6, np.zeros(2), WIDE_FOV
        ),
    ]
    config = prepare_sensors(sensors, Environment(ephemeris=cast(EphemerisModel, object())))
    refs = np.array([np.zeros(3), WIDE_SUN, WIDE_NADIR])
    psd = np.eye(3) * 1e-8

    # The pinned values below are for alpha = 1, beta = 2, kappa = 0 (the weights of
    # the numpy filter that produced them), so the tuning is passed explicitly.
    tuning = {"alpha": 1.0, "beta": 2.0, "kappa": 0.0}
    # Underweighting off: the plain unscented update.
    q1, w1, p1 = step(
        WIDE_Q0, WIDE_W0, WIDE_P0, psd, 1.0, WIDE_READINGS, config, references=refs,
        fine_sensor_underweighting=False, **tuning,
    )
    np.testing.assert_allclose(q1, WIDE_Q_REF, atol=1e-9)
    np.testing.assert_allclose(w1, WIDE_W_REF, atol=1e-9)
    np.testing.assert_allclose(p1, WIDE_P_REF, atol=1e-9)

    # Underweighting on: the computed second-order covariance is added to R.
    q2, w2, p2 = step(
        WIDE_Q0, WIDE_W0, WIDE_P0, psd, 1.0, WIDE_READINGS, config, references=refs,
        fine_sensor_underweighting=True, **tuning,
    )
    np.testing.assert_allclose(q2, WIDE_UNDERWEIGHTED_Q_REF, atol=1e-9)
    np.testing.assert_allclose(w2, WIDE_UNDERWEIGHTED_W_REF, atol=1e-9)
    np.testing.assert_allclose(p2, WIDE_UNDERWEIGHTED_P_REF, atol=1e-9)

    # Small prior: the added term equals the Hessian form of the second-order covariance.
    q3, w3, p3 = step(
        WIDE_Q0, WIDE_W0, SMALL_P0, psd, 1.0, WIDE_READINGS, config, references=refs,
        fine_sensor_underweighting=True, **tuning,
    )
    np.testing.assert_allclose(q3, SMALL_UNDERWEIGHTED_Q_REF, atol=2e-8)
    np.testing.assert_allclose(w3, SMALL_UNDERWEIGHTED_W_REF, atol=2e-8)
    np.testing.assert_allclose(p3, SMALL_UNDERWEIGHTED_P_REF, atol=1e-11)

    # The reading is the gate: without fine readings the step is a prediction.
    q_nan, _, p_nan = step(
        WIDE_Q0, WIDE_W0, WIDE_P0, psd, 1.0, np.full(4, np.nan), config, references=refs
    )
    q_pred, _, p_pred = predict(WIDE_Q0, WIDE_W0, WIDE_P0, psd, 1.0)
    np.testing.assert_allclose(q_nan, q_pred, atol=1e-13)
    np.testing.assert_allclose(p_nan, p_pred, atol=1e-13)


@pytest.mark.parametrize("augmented", [False, True])
def test_state_downdate_failure_is_not_a_skipped_reading(
    monkeypatch: pytest.MonkeyPatch, augmented: bool
) -> None:
    from importlib import import_module

    package = "GenADCS.backends.python.hardware.ADCS_subsystem.estimator.attitude_estimator"

    # Force the correction function to fail as it would on an unrecoverable
    # state factor. Use the Python entry points to isolate the injected fault
    # even when Numba is enabled. Actual singular innovations have their own tests.
    def failed_downdate(*args: object) -> None:
        raise ValueError("state covariance downdate failed")

    zero = np.zeros(3)
    psd = np.zeros((3, 3))
    gyro = Gyroscope(zero, IDENTITY, IDENTITY, 10.0, np.eye(3) * 1e-6, zero)
    config = prepare_sensors([gyro], Environment())
    args: tuple[object, ...]
    if augmented:
        aug = import_module(package + ".augmented_attitude_srukf")
        monkeypatch.setattr(aug, "_correct_srukf_augmented", failed_downdate)
        run = aug._step_augmented_srukf
        monkeypatch.setattr(aug, "_step_augmented_srukf", getattr(run, "py_func", run))
        update = getattr(aug.step_augmented_srukf, "py_func", aug.step_augmented_srukf)
        args = (
            IDENTITY,
            zero,
            zero,
            np.eye(9),
            psd,
            zero,
            np.array([3, 0, 3, 0, 3, 0, 3, 3]),
            np.array([[0, 3]]),
            np.eye(3),
            zero,
            zero,
            0.0,
            zero,
            config,
        )
    else:
        plain = import_module(package + ".attitude_sequential_srukf")
        monkeypatch.setattr(plain, "_correct_srukf", failed_downdate)
        update = getattr(plain.step, "py_func", plain.step)
        args = (IDENTITY, zero, np.eye(6), psd, 0.0, zero, config)
    with pytest.raises(ValueError, match="state covariance downdate failed"):
        update(*args)
