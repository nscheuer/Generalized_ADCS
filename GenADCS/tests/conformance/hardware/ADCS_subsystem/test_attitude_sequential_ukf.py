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
WIDE_Q_REF = np.array([0.999484281507, -0.0319880367583, -0.00224797723274, 0.00169797592265])
WIDE_W_REF = np.array([0.00992169259504, -0.0199221276038, 0.00494109476751])
WIDE_P_REF = np.array(
    [
        [
            0.0705317568889, -0.000503417551062, 0.0141539127804,
            -2.82666152664e-05, 2.00522710584e-06, -3.24388950617e-06,
        ],
        [
            -0.000503417551062, 0.017573306382, -0.00724530865686,
            1.21587177107e-08, -6.7152025309e-06, 3.46846613331e-06,
        ],
        [
            0.0141539127804, -0.00724530865686, 0.0153472874866,
            -5.9456995586e-06, 2.80296872875e-06, -5.82078080055e-06,
        ],
        [
            -2.82666152664e-05, 1.21587177107e-08, -5.9456995586e-06,
            9.99813564974e-05, -7.18818205711e-10, 1.40023035994e-09,
        ],
        [
            2.00522710584e-06, -6.7152025309e-06, 2.80296872875e-06,
            -7.18818205711e-10, 9.99726360097e-05, -1.27865057735e-09,
        ],
        [
            -3.24388950617e-06, 3.46846613331e-06, -5.82078080055e-06,
            1.40023035994e-09, -1.27865057735e-09, 9.99723177827e-05,
        ],
    ]
)

# The same tick with ``fine_sensor_underweighting``. A numpy filter (no GenADCS
# code) adds to each fine sensor's R the cross terms of (1/2) tr(H_a P H_b P),
# from second differences of the atan2 angles half-way between its own sigma
# points; here tr(R + B) / tr(R) is 2.2e4 (Sun) and 1.8e3 (Earth).
WIDE_UNDERWEIGHTED_Q_REF = np.array([0.999234726716, -0.039066247735, -0.00183754247823, -0.000642377930568])
WIDE_UNDERWEIGHTED_W_REF = np.array([0.00992743601526, -0.0199226954475, 0.00494247236684])
WIDE_UNDERWEIGHTED_P_REF = np.array(
    [
        [
            0.0829654281769, 0.00362838357346, 0.0181479985635,
            -3.3426004112e-05, 6.01572025247e-07, -4.27623179814e-06,
        ],
        [
            0.00362838357346, 0.0263708259686, -0.00545757965282,
            -1.89294929135e-06, -1.0148968232e-05, 3.15554791831e-06,
        ],
        [
            0.0181479985635, -0.00545757965282, 0.0187825198172,
            -7.6890841341e-06, 2.14460459047e-06, -6.96862654845e-06,
        ],
        [
            -3.3426004112e-05, -1.89294929135e-06, -7.6890841341e-06,
            9.99835048418e-05, -5.94386292593e-11, 1.85646599423e-09,
        ],
        [
            6.01572025247e-07, -1.0148968232e-05, 2.14460459047e-06,
            -5.94386292593e-11, 9.99739795535e-05, -1.16563682754e-09,
        ],
        [
            -4.27623179814e-06, 3.15554791831e-06, -6.96862654845e-06,
            1.85646599423e-09, -1.16563682754e-09, 9.99727183062e-05,
        ],
    ]
)

# From a 1 mrad attitude prior (10 mrad after the prediction) the same numpy
# filter computes the cross terms from a numerical Hessian of the angles at the
# estimate, B_ab = sum_(i<j) (C^T H_a C)_ij (C^T H_b C)_ij. The update without
# underweighting is 9e-6 away in the quaternion.
SMALL_UNDERWEIGHTED_Q_REF = np.array([0.999447393788, 0.0154554268253, -0.0262183759154, 0.0133653879717])
SMALL_UNDERWEIGHTED_W_REF = np.array([-0.275533025003, 0.225254539883, -0.160243908346])
SMALL_UNDERWEIGHTED_P_REF = np.array(
    [
        [
            1.35266557878e-06, 4.29892718834e-07, 1.28692409922e-06,
            -1.48847757611e-06, -4.43331767114e-07, -1.03480858026e-06,
        ],
        [
            4.29892718834e-07, 9.42469152333e-07, 6.49603335457e-07,
            -5.57007655524e-07, -9.51123982078e-07, -4.52675799192e-07,
        ],
        [
            1.28692409922e-06, 6.49603335457e-07, 3.43380636806e-06,
            -1.69445124254e-06, -9.29432964589e-07, -3.06884525276e-06,
        ],
        [
            -1.48847757611e-06, -5.57007655524e-07, -1.69445124254e-06,
            2.67017620825e-06, 6.03751934286e-07, 1.39416070245e-06,
        ],
        [
            -4.43331767114e-07, -9.51123982078e-07, -9.29432964589e-07,
            6.03751934286e-07, 1.98644747616e-06, 7.18157124682e-07,
        ],
        [
            -1.03480858026e-06, -4.52675799192e-07, -3.06884525276e-06,
            1.39416070245e-06, 7.18157124682e-07, 3.76511961565e-06,
        ],
    ]
)
SMALL_P0 = np.diag([1e-6, 1e-6, 1e-6, 1e-4, 1e-4, 1e-4])


def test_ukf_fine_sensor_underweighting_switch_conformance(adcs_api: Any) -> None:
    args = (IDENTITY, np.zeros(3), np.eye(6) * 0.1, 1e-5)
    estimator_cls = adcs_api.AttitudeSequentialUKF
    assert estimator_cls(*args).fine_sensor_underweighting is False
    assert estimator_cls(*args, fine_sensor_underweighting=True).fine_sensor_underweighting is True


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

    q1, w1, p1 = step_fn(WIDE_Q0, WIDE_W0, WIDE_P0, psd, 1.0, WIDE_READINGS, sensors, **extra)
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
    q_pred, _, p_pred = predict_fn(WIDE_Q0, WIDE_W0, WIDE_P0, psd, 1.0)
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
