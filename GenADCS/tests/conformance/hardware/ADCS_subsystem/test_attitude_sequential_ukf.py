"""Cross-backend conformance tests for AttitudeSequentialUKF."""

from importlib import import_module
from typing import Any, cast

import numpy as np
import pytest

from GenADCS.backends.python.environment import Environment
from GenADCS.backends.python.environment.ephemeris import EphemerisModel
from GenADCS.backends.python.hardware.ADCS_subsystem.sensors import (
    AutonomousStarTracker,
    FineEarthSensor,
    FineSunSensor,
    Gyroscope,
    Sensor,
)
from GenADCS.backends.python.hardware.ADCS_subsystem.sensors.sensor_sampling import (
    prepare_sensors,
)

IDENTITY = np.array([1.0, 0.0, 0.0, 0.0])


def _backend_name(adcs_api: Any) -> str:
    return adcs_api.__name__.split(".")[2]


def _ukf_kernels(adcs_api: Any) -> tuple[Any, Any, Any]:
    name = _backend_name(adcs_api)
    if name == "python":
        mod = import_module(
            "GenADCS.backends.python.hardware.ADCS_subsystem.estimator.attitude_estimator.attitude_sequential_ukf"
        )
        return mod.predict, mod.step, None
    if name == "cpp":
        mod = import_module(
            "GenADCS.backends.cpp.hardware.ADCS_subsystem.estimator.attitude_estimator._attitude_estimator"
        )
        return mod.ukf_predict, mod.ukf_step, mod.Sensor
    mod = import_module(
        "GenADCS.backends.rust.hardware.ADCS_subsystem.estimator.attitude_estimator"
    )
    return mod.ukf_predict, mod.ukf_step, None


def _build_sensors(sensor_cls: Any) -> Any:
    gyro = Gyroscope(np.zeros(3), IDENTITY, IDENTITY, 10.0, np.eye(3) * 1e-6, np.zeros(3))
    tracker = AutonomousStarTracker(
        np.zeros(3), IDENTITY, IDENTITY, 10.0, np.eye(3) * 1e-6, np.zeros(3)
    )
    if sensor_cls is None:
        return prepare_sensors(
            cast(list[Sensor], [gyro, tracker]),
            Environment(ephemeris=cast(EphemerisModel, object())),
        )
    s_gyro = sensor_cls()
    s_gyro.code = 0
    s_gyro.offset = 0
    s_gyro.noise_cholesky = np.eye(3) * 1e-3
    s_tracker = sensor_cls()
    s_tracker.code = 2
    s_tracker.offset = 3
    s_tracker.noise_cholesky = np.eye(3) * 1e-3
    return [s_gyro, s_tracker]


def _star_trackers(sensor_cls: Any, sigmas: list[float]) -> Any:
    """One identity-mounted star tracker per noise sigma (rad)."""
    if sensor_cls is None:
        trackers = [
            AutonomousStarTracker(
                np.zeros(3), IDENTITY, IDENTITY, 10.0, np.eye(3) * s**2, np.zeros(3)
            )
            for s in sigmas
        ]
        return prepare_sensors(
            cast(list[Sensor], trackers),
            Environment(ephemeris=cast(EphemerisModel, object())),
        )
    out = []
    for i, s in enumerate(sigmas):
        tracker = sensor_cls()
        tracker.code = 2
        tracker.offset = 4 * i
        tracker.noise_cholesky = np.eye(3) * s
        out.append(tracker)
    return out


def _rotated_prior(d: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Prior with attitude block U diag(d) U^T and rate block 1e-4 I, and U."""
    axis = np.array([1.0, 2.0, 3.0]) / np.sqrt(14.0)
    k = np.array(
        [[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]]
    )
    u = np.eye(3) + np.sin(0.7) * k + (1.0 - np.cos(0.7)) * k @ k
    p = np.eye(6) * 1e-4
    p[:3, :3] = u @ np.diag(d) @ u.T
    p[:3, :3] = 0.5 * (p[:3, :3] + p[:3, :3].T)
    return p, u


def test_ukf_constructor_and_prepare_conformance(adcs_api: Any) -> None:
    record: Any = (
        {"estimated_rate"} if _backend_name(adcs_api) == "cpp" else ("estimated_rate",)
    )
    ukf = adcs_api.AttitudeSequentialUKF(
        np.array([2.0, 0.0, 0.0, 0.0]),
        np.array([0.1, -0.2, 0.3]),
        np.eye(6) * 0.1,
        1e-5,
        alpha=0.5,
        beta=2.0,
        kappa=0.0,
        record=record,
    )
    q, w, p, a = ukf.prepare()
    assert (q.shape, w.shape, p.shape, a.shape) == ((4,), (3,), (6, 6), (3, 3))
    np.testing.assert_allclose(q, IDENTITY, atol=1e-14)
    np.testing.assert_allclose(w, [0.1, -0.2, 0.3], atol=1e-14)
    np.testing.assert_allclose(p, np.eye(6) * 0.1, atol=1e-14)
    np.testing.assert_allclose(a, np.eye(3) * 1e-5, atol=1e-14)
    np.testing.assert_allclose(ukf.ukf_params, [0.5, 2.0, 0.0], atol=1e-14)


def test_ukf_invalid_inputs_raise_errors(adcs_api: Any) -> None:
    w = np.zeros(3)
    p = np.eye(6) * 0.1
    psd = np.eye(3) * 1e-5

    with pytest.raises((ValueError, TypeError)):
        adcs_api.AttitudeSequentialUKF(IDENTITY, w, np.eye(7), psd)
    bad_asym = np.eye(6) * 0.1
    bad_asym[0, 1] = 0.05
    with pytest.raises(ValueError):
        adcs_api.AttitudeSequentialUKF(IDENTITY, w, bad_asym, psd)
    bad_neg = np.eye(6) * 0.1
    bad_neg[0, 0] = -1.0
    with pytest.raises(ValueError):
        adcs_api.AttitudeSequentialUKF(IDENTITY, w, bad_neg, psd)


def test_ukf_predict_and_step_conformance(adcs_api: Any) -> None:
    predict_fn, step_fn, sensor_cls = _ukf_kernels(adcs_api)
    q0 = np.array([0.9984379, 0.04997396, -0.02498698, 0.00999479])
    q0 /= np.linalg.norm(q0)
    w0 = np.array([0.15, -0.08, 0.04])
    p0 = np.eye(6) * 0.05
    psd = np.diag([1e-5, 2e-5, 1.5e-5])

    q1, w1, p1 = predict_fn(q0, w0, p0, psd, 0.25)
    np.testing.assert_allclose(np.linalg.norm(q1), 1.0, atol=1e-14)
    np.testing.assert_allclose(w1, w0, atol=1e-14)
    np.testing.assert_allclose(p1, p1.T, atol=1e-13)
    assert np.linalg.eigvalsh(p1).min() >= -1e-12

    sensors = _build_sensors(sensor_cls)
    readings = np.array([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0])
    q2, w2, p2 = step_fn(q1, w1, p1, psd, 0.1, readings, sensors)
    assert np.linalg.norm(w2) < np.linalg.norm(w1)
    assert np.linalg.norm(q2[1:]) < np.linalg.norm(q1[1:])
    assert np.linalg.eigvalsh(p2).min() >= -1e-12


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


def test_ukf_fine_sensor_underweighting_switch_conformance(adcs_api: Any) -> None:
    args = (IDENTITY, np.zeros(3), np.eye(6) * 0.1, 1e-5)
    estimator_cls = adcs_api.AttitudeSequentialUKF
    assert estimator_cls(*args).fine_sensor_underweighting is True
    assert estimator_cls(*args, fine_sensor_underweighting=False).fine_sensor_underweighting is False


def test_ukf_fuses_fine_sensor_readings_when_sigma_points_leave_fov(adcs_api: Any) -> None:
    predict_fn, step_fn, sensor_cls = _ukf_kernels(adcs_api)
    psd = np.eye(3) * 1e-8
    if sensor_cls is None:
        sensors = prepare_sensors(
            cast(
                list[Sensor],
                [
                    FineSunSensor(
                        np.zeros(3), IDENTITY, IDENTITY, np.eye(2) * 1e-6,
                        np.array([0.002, -0.001]), WIDE_FOV,
                    ),
                    FineEarthSensor(
                        np.zeros(3), WIDE_FES_MOUNT, IDENTITY, np.eye(2) * 4e-6,
                        np.zeros(2), WIDE_FOV,
                    ),
                ],
            ),
            Environment(ephemeris=cast(EphemerisModel, object())),
        )
        extra: dict[str, Any] = {"references": np.array([np.zeros(3), WIDE_SUN, WIDE_NADIR])}
    else:
        fss = sensor_cls()
        fss.code = 4
        fss.offset = 0
        fss.bias = np.array([0.002, -0.001, 0.0])
        fss.noise_cholesky = np.eye(3) * 1e-3
        fss.fov = WIDE_FOV
        fss.reference = WIDE_SUN
        fes = sensor_cls()
        fes.code = 5
        fes.offset = 2
        fes.orientation = WIDE_FES_MOUNT
        fes.noise_cholesky = np.eye(3) * 2e-3
        fes.fov = WIDE_FOV
        fes.reference = WIDE_NADIR
        sensors = [fss, fes]
        extra = {}

    # The pinned values below are for alpha = 1, beta = 2, kappa = 0 (the weights of
    # the numpy filter that produced them), so the tuning is passed explicitly.
    extra.update(alpha=1.0, beta=2.0, kappa=0.0)
    # Underweighting off: the plain unscented update.
    q1, w1, p1 = step_fn(
        WIDE_Q0, WIDE_W0, WIDE_P0, psd, 1.0, WIDE_READINGS, sensors,
        fine_sensor_underweighting=False, **extra,
    )
    np.testing.assert_allclose(q1, WIDE_Q_REF, atol=1e-9)
    np.testing.assert_allclose(w1, WIDE_W_REF, atol=1e-9)
    np.testing.assert_allclose(p1, WIDE_P_REF, atol=1e-9)

    # Underweighting on: the computed second-order covariance is added to R.
    q2, w2, p2 = step_fn(
        WIDE_Q0, WIDE_W0, WIDE_P0, psd, 1.0, WIDE_READINGS, sensors,
        fine_sensor_underweighting=True, **extra,
    )
    np.testing.assert_allclose(q2, WIDE_UNDERWEIGHTED_Q_REF, atol=1e-9)
    np.testing.assert_allclose(w2, WIDE_UNDERWEIGHTED_W_REF, atol=1e-9)
    np.testing.assert_allclose(p2, WIDE_UNDERWEIGHTED_P_REF, atol=1e-9)

    # Small prior: the added term equals the Hessian form of the second-order covariance.
    q3, w3, p3 = step_fn(
        WIDE_Q0, WIDE_W0, SMALL_P0, psd, 1.0, WIDE_READINGS, sensors,
        fine_sensor_underweighting=True, **extra,
    )
    np.testing.assert_allclose(q3, SMALL_UNDERWEIGHTED_Q_REF, atol=2e-8)
    np.testing.assert_allclose(w3, SMALL_UNDERWEIGHTED_W_REF, atol=2e-8)
    np.testing.assert_allclose(p3, SMALL_UNDERWEIGHTED_P_REF, atol=1e-11)

    # The reading is the gate: without fine readings the step is a prediction.
    q_nan, _, p_nan = step_fn(
        WIDE_Q0, WIDE_W0, WIDE_P0, psd, 1.0, np.full(4, np.nan), sensors, **extra
    )
    q_pred, _, p_pred = predict_fn(WIDE_Q0, WIDE_W0, WIDE_P0, psd, 1.0, 1.0, 2.0, 0.0)
    np.testing.assert_allclose(q_nan, q_pred, atol=1e-13)
    np.testing.assert_allclose(p_nan, p_pred, atol=1e-13)


def test_ukf_star_tracker_update_on_ill_conditioned_prior(adcs_api: Any) -> None:
    """P_zz = P_a + R with cond 7e8. The star tracker sees the attitude error
    directly and the reading equals the estimate, so the unscented update must
    give the information-form posterior U diag(d r / (d + r)) U^T."""
    _, step_fn, sensor_cls = _ukf_kernels(adcs_api)
    d = np.array([7e-3, 1e-6, 9e-12])
    r = 1e-12
    p0, u = _rotated_prior(d)
    _, _, p1 = step_fn(
        IDENTITY,
        np.zeros(3),
        p0,
        np.zeros((3, 3)),
        0.0,
        IDENTITY.copy(),
        _star_trackers(sensor_cls, [np.sqrt(r)]),
    )
    exact = u @ np.diag(d * r / (d + r)) @ u.T
    np.testing.assert_allclose(
        p1[:3, :3], exact, rtol=0.0, atol=1e-4 * np.abs(exact).max()
    )
    np.testing.assert_allclose(p1[3:, 3:], np.eye(3) * 1e-4, rtol=0.0, atol=1e-12)
    np.testing.assert_allclose(p1[:3, 3:], 0.0, rtol=0.0, atol=1e-12)
