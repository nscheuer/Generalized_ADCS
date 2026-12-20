"""Fine Sun/Earth sensor updates near the edge of the field of view.

``AttitudeBatchedUKF``, ``AugmentedAttitudeUKF`` and ``AugmentedAttitudeSRUKF``
on Python, C++ and Rust. The Sun sits 55 deg off the boresight of a fine Sun
sensor with a 60 deg half-angle, and the prior is 0.4 rad wide, so sigma
points predict the Sun (and the Earth) outside the field of view while the
sensors themselves return valid readings. Those readings must be used.

Expected values do not come from any GenADCS backend:

* the scene is built from geometry (direction cosine matrices written out in
  this file), and errors are measured against the true attitude;
* the one-tick posterior is compared with ``reference_update`` below, a
  textbook scaled unscented Kalman update on the plain ``atan2`` angle model
  (circular mean of the sigma-point angles), one sensor at a time. It
  reproduces the published one-tick values of the sequential UKF conformance
  test (``WIDE_*`` in ``test_attitude_sequential_ukf.py``), which were
  computed the same way.

The fine sensors are applied one at a time by all three filters. The batched
UKF stacks the other sensors first; with one gyroscope that stack is the
gyroscope update alone, so the sensor order of the reference is gyroscope,
Sun sensor, Earth sensor.
"""

from importlib import import_module
from typing import Any, cast

import numpy as np
import pytest

from GenADCS.backends.python.environment import Environment
from GenADCS.backends.python.environment.ephemeris import EphemerisModel
from GenADCS.backends.python.hardware.ADCS_subsystem.sensors import (
    FineEarthSensor,
    FineSunSensor,
    Gyroscope,
    Sensor,
)
from GenADCS.backends.python.hardware.ADCS_subsystem.sensors.sensor_sampling import (
    prepare_sensors,
)

IDENTITY = np.array([1.0, 0.0, 0.0, 0.0])
FILTERS = ("batched_ukf", "augmented_ukf", "augmented_srukf")
PSD = np.eye(3) * 1e-8
# The numpy reference below uses alpha = 1, beta = 2, kappa = 0, so the filters are
# run with that tuning (the default of the six-state filters; the augmented ones use 3 - n).
REFERENCE_TUNING = {"alpha": 1.0, "beta": 2.0, "kappa": 0.0}

# --------------------------------------------------------------------------
# Independent numpy model: quaternions, angle model and unscented update.
# q is Hamilton, scalar first, and maps inertial vectors into the body frame.
# --------------------------------------------------------------------------


def _cross_matrix(v: np.ndarray) -> np.ndarray:
    return np.array([[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]])


def _dcm(q: np.ndarray) -> np.ndarray:
    """Matrix of ``x -> q x q*``: it maps inertial vectors into the body frame."""
    q = q / np.linalg.norm(q)
    s, v = q[0], q[1:]
    return (s * s - v @ v) * np.eye(3) + 2.0 * np.outer(v, v) + 2.0 * s * _cross_matrix(v)


def _exp(rotation_vector: np.ndarray) -> np.ndarray:
    angle = np.linalg.norm(rotation_vector)
    if angle < 1e-12:
        return np.concatenate(([1.0], 0.5 * rotation_vector))
    return np.concatenate(
        ([np.cos(0.5 * angle)], np.sin(0.5 * angle) * rotation_vector / angle)
    )


def _mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.concatenate(
        (
            [a[0] * b[0] - a[1:] @ b[1:]],
            a[0] * b[1:] + b[0] * a[1:] + np.cross(a[1:], b[1:]),
        )
    )


def _left_jacobian(d: np.ndarray) -> np.ndarray:
    """Left Jacobian of SO(3): I + (1 - cos t)/t^2 [d x] + (t - sin t)/t^3 [d x]^2."""
    t = float(np.linalg.norm(d))
    k = np.array([[0.0, -d[2], d[1]], [d[2], 0.0, -d[0]], [-d[1], d[0], 0.0]])
    if t < 1e-8:
        return np.eye(3) + 0.5 * k
    return np.eye(3) + (1.0 - np.cos(t)) / t**2 * k + (t - np.sin(t)) / t**3 * k @ k


def _wrap(x: np.ndarray) -> np.ndarray:
    return (x + np.pi) % (2.0 * np.pi) - np.pi


def _angles(q: np.ndarray, mount: np.ndarray, target: np.ndarray) -> np.ndarray:
    """The two angles of a fine sensor: atan2(x, z) and atan2(y, z) of the target."""
    s = _dcm(mount) @ _dcm(q) @ target
    return np.array([np.arctan2(s[0], s[2]), np.arctan2(s[1], s[2])])


def _attitude_error(q: np.ndarray, truth_dcm: np.ndarray) -> float:
    """Rotation angle between an estimate and the true attitude matrix [rad]."""
    cosine = 0.5 * (np.trace(_dcm(q) @ truth_dcm.T) - 1.0)
    return float(np.arccos(np.clip(cosine, -1.0, 1.0)))


def reference_update(
    q: np.ndarray, w: np.ndarray, p: np.ndarray, sensors: list[dict[str, Any]]
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Scaled unscented update (alpha=1, beta=2, kappa=0), one sensor at a time.

    Error state ``[rotation vector, rate]`` with ``q_true = Exp(d) q``; sigma
    points ``+-sqrt(6) L_i`` from ``P = L L^T``; weights ``w_m = [0, 1/12...]``
    and ``w_c = [2, 1/12...]``; ``K = P_xz P_zz^-1``; exact reset
    ``J_l(d)`` (left Jacobian of SO(3)) of the attitude block after each sensor.
    """
    n = 6
    w_m = np.full(2 * n + 1, 1.0 / (2 * n))
    w_c = w_m.copy()
    w_m[0], w_c[0] = 0.0, 2.0
    for sensor in sensors:
        chol = np.linalg.cholesky(p)
        offsets = np.zeros((2 * n + 1, n))
        for i in range(n):
            offsets[1 + i] = np.sqrt(n) * chol[:, i]
            offsets[1 + n + i] = -np.sqrt(n) * chol[:, i]
        if sensor["kind"] == "gyro":
            z = (w + offsets[:, 3:]) + sensor["bias"]
            mean = w_m @ z
            dz = z - mean
            residual = sensor["reading"] - mean
        else:
            z = np.array(
                [
                    _angles(_mul(_exp(o[:3]), q), sensor["mount"], sensor["target"])
                    + sensor["bias"]
                    for o in offsets
                ]
            )
            mean = np.arctan2(w_m @ np.sin(z), w_m @ np.cos(z))  # circular mean
            dz = _wrap(z - mean)
            residual = _wrap(sensor["reading"] - mean)
        p_zz = (dz.T * w_c) @ dz + sensor["noise"]
        p_xz = (offsets.T * w_c) @ dz
        gain = p_xz @ np.linalg.inv(p_zz)
        delta = gain @ residual
        q = _mul(_exp(delta[:3]), q)
        q = q / np.linalg.norm(q)
        w = w + delta[3:]
        reset = np.eye(n)
        reset[:3, :3] = _left_jacobian(delta[:3])
        p = reset @ (p - gain @ p_zz @ gain.T) @ reset.T
        p = 0.5 * (p + p.T)
    return q, w, p


# --------------------------------------------------------------------------
# Scene: the Sun 55 deg off the Sun sensor boresight (field of view +-60 deg).
# --------------------------------------------------------------------------

FOV = np.deg2rad([60.0, 60.0])
# Earth sensor boresight along body +x (rotation by -90 deg about body y).
FES_MOUNT = np.array([np.sqrt(0.5), 0.0, -np.sqrt(0.5), 0.0])
FSS_BIAS = np.array([0.002, -0.001])
GYRO_NOISE = np.eye(3) * 1e-8
FSS_NOISE = np.eye(2) * 1e-6
FES_NOISE = np.eye(2) * 4e-6

TRUE_Q = np.array([0.82, 0.31, -0.42, 0.23]) / np.linalg.norm([0.82, 0.31, -0.42, 0.23])
TRUE_DCM = _dcm(TRUE_Q)
TRUE_RATE = np.array([0.001, 0.003, 0.002])
# Target directions in the two sensor frames: 55 deg and 8 deg for the Sun,
# 10 deg and -15 deg for the Earth.
_SUN_SENSOR = np.array([np.tan(np.deg2rad(55.0)), np.tan(np.deg2rad(8.0)), 1.0])
_NADIR_SENSOR = np.array([np.tan(np.deg2rad(10.0)), np.tan(np.deg2rad(-15.0)), 1.0])
SUN = TRUE_DCM.T @ (_SUN_SENSOR / np.linalg.norm(_SUN_SENSOR))
NADIR = TRUE_DCM.T @ _dcm(FES_MOUNT).T @ (_NADIR_SENSOR / np.linalg.norm(_NADIR_SENSOR))
REFERENCES = np.array([np.zeros(3), SUN, NADIR])

# Prior: 0.39 rad from the truth, 0.4 rad standard deviation per axis. The
# sigma points are sqrt(6) * 0.4 rad = 56 deg from the mean.
PRIOR_ERROR = np.array([0.20, -0.30, 0.15])
PRIOR_Q = _mul(_exp(-PRIOR_ERROR), TRUE_Q)
PRIOR_RATE = TRUE_RATE + np.array([0.002, 0.001, -0.003])
PRIOR_P = np.diag([0.16, 0.16, 0.16, 1e-4, 1e-4, 1e-4])


def _true_readings(truth_dcm: np.ndarray, rate: np.ndarray) -> np.ndarray:
    """Noise-free readings [gyro (3), Sun angles (2), Earth angles (2)] from geometry."""
    sun = truth_dcm @ SUN
    nadir = _dcm(FES_MOUNT) @ truth_dcm @ NADIR
    return np.concatenate(
        (
            rate,
            np.arctan2(sun[:2], sun[2]) + FSS_BIAS,
            np.arctan2(nadir[:2], nadir[2]),
        )
    )


# Small fixed reading errors, about one standard deviation each.
READINGS = _true_readings(TRUE_DCM, TRUE_RATE) + np.array(
    [1e-4, -5e-5, 8e-5, 8e-4, -6e-4, -1.5e-3, 1.1e-3]
)


def _reference_sensors(readings: np.ndarray) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = [
        {"kind": "gyro", "bias": np.zeros(3), "noise": GYRO_NOISE, "reading": readings[:3]}
    ]
    if np.all(np.isfinite(readings[3:5])):
        out.append(
            {"kind": "fine", "mount": IDENTITY, "target": SUN, "bias": FSS_BIAS,
             "noise": FSS_NOISE, "reading": readings[3:5]}
        )
    if np.all(np.isfinite(readings[5:7])):
        out.append(
            {"kind": "fine", "mount": FES_MOUNT, "target": NADIR, "bias": np.zeros(2),
             "noise": FES_NOISE, "reading": readings[5:7]}
        )
    return out


# --------------------------------------------------------------------------
# Backend plumbing.
# --------------------------------------------------------------------------


def _backend_name(adcs_api: Any) -> str:
    return adcs_api.__name__.split(".")[2]


def _sensors(
    adcs_api: Any, noiseless_fine: bool = False
) -> tuple[list[Any], Any, dict[str, Any]]:
    """(sensors for build_augmented_config, sensors for the step kernel, step kwargs).

    ``noiseless_fine`` sets the noise of the two fine sensors to exactly zero.
    """
    if _backend_name(adcs_api) == "cpp":
        sensor_cls = import_module(
            "GenADCS.backends.cpp.hardware.ADCS_subsystem.estimator.attitude_estimator._attitude_estimator"
        ).Sensor
        gyro = sensor_cls()
        gyro.code = 0
        gyro.offset = 0
        gyro.noise_cholesky = np.eye(3) * 1e-4
        fss = sensor_cls()
        fss.code = 4
        fss.offset = 3
        fss.bias = np.array([FSS_BIAS[0], FSS_BIAS[1], 0.0])
        fss.noise_cholesky = np.eye(3) * 1e-3
        fss.fov = FOV
        fss.reference = SUN
        fes = sensor_cls()
        fes.code = 5
        fes.offset = 5
        fes.orientation = FES_MOUNT
        fes.noise_cholesky = np.eye(3) * 2e-3
        fes.fov = FOV
        fes.reference = NADIR
        if noiseless_fine:
            fss.noise_cholesky = np.zeros((3, 3))
            fes.noise_cholesky = np.zeros((3, 3))
        sensors = [gyro, fss, fes]
        return sensors, sensors, {}
    python_sensors = [
        Gyroscope(np.zeros(3), IDENTITY, IDENTITY, 10.0, GYRO_NOISE, np.zeros(3)),
        FineSunSensor(np.zeros(3), IDENTITY, IDENTITY, FSS_NOISE, FSS_BIAS, FOV),
        FineEarthSensor(np.zeros(3), FES_MOUNT, IDENTITY, FES_NOISE, np.zeros(2), FOV),
    ]
    prepared = prepare_sensors(
        cast(list[Sensor], python_sensors),
        Environment(ephemeris=cast(EphemerisModel, object())),
    )
    if noiseless_fine:
        # Index 4 of the prepared sensor rows is the noise Cholesky factor.
        prepared[4][1:] = 0.0
    return python_sensors, prepared, {"references": REFERENCES}


def _make_step(adcs_api: Any, filter_name: str, noiseless_fine: bool = False) -> Any:
    """``step(q, w, p, dt, readings) -> (q, w, p)`` for one filter on one backend."""
    name = _backend_name(adcs_api)
    config_sensors, step_sensors, kwargs = _sensors(adcs_api, noiseless_fine)
    if filter_name in ("batched_ukf", "ukf", "srukf"):
        if name == "python":
            module_name = "batched_ukf" if filter_name == "batched_ukf" else f"sequential_{filter_name}"
            kernel = import_module(
                f"GenADCS.backends.python.hardware.ADCS_subsystem.estimator.attitude_estimator.attitude_{module_name}"
            ).step
        else:
            module = import_module(f"{adcs_api.__name__}.estimator.attitude_estimator")
            kernel = getattr(module, f"{filter_name}_step")

        def step(q: Any, w: Any, p: Any, dt: float, readings: Any) -> Any:
            return kernel(q, w, p, PSD, dt, readings, step_sensors, **kwargs, **REFERENCE_TUNING)

        return step

    module = import_module(f"{adcs_api.__name__}.estimator.attitude_estimator")
    if filter_name == "augmented_ukf":
        estimator_cls, kernel = adcs_api.AugmentedAttitudeUKF, module.step_augmented_ukf
    else:
        estimator_cls, kernel = adcs_api.AugmentedAttitudeSRUKF, module.step_augmented_srukf
    # No augmented blocks: the state is the six attitude and rate errors.
    estimator = estimator_cls(PRIOR_Q, PRIOR_RATE, PRIOR_P, 1e-8)
    aug_state, aug_psd, aug_meta, bias_map, inertia = estimator.build_augmented_config(
        sensors=config_sensors
    )
    assert aug_state.size == 0
    # The reference is the plain update: switch the underweighting (on by
    # default) off.
    kwargs = {**kwargs, "fine_sensor_underweighting": False}

    def step_augmented(q: Any, w: Any, p: Any, dt: float, readings: Any) -> Any:
        q1, w1, _, p1 = kernel(
            q, w, aug_state, p, PSD, aug_psd, aug_meta, bias_map, inertia,
            np.zeros(3), np.zeros(3), dt, readings, step_sensors, **kwargs,
            **REFERENCE_TUNING,
        )
        return q1, w1, p1

    return step_augmented


# A direct step warns once for each fine sensor (sensors 1 and 2) it skips.
SKIPPED_FINE_SENSORS = [
    f"measurement update of sensor {i} skipped "
    "(singular innovation covariance or non-finite prediction)"
    for i in (1, 2)
]


def _skip_warnings(caught: Any) -> list[str]:
    return sorted(str(w.message) for w in caught if "skipped" in str(w.message))


def _same_rotation(q_a: np.ndarray, q_b: np.ndarray, atol: float) -> None:
    np.testing.assert_allclose(_dcm(np.asarray(q_a)), _dcm(q_b), atol=atol)


# --------------------------------------------------------------------------
# Tests.
# --------------------------------------------------------------------------


def _log(q: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(q[1:])
    if norm < 1e-15:
        return 2.0 * q[1:]
    return 2.0 * np.arctan2(norm, q[0]) * q[1:] / norm


def _reference_predict(
    q: np.ndarray, w: np.ndarray, p: np.ndarray, psd: float, dt: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Unscented prediction of the constant-rate model.

    Each sigma point turns by its own rate, ``q <- Exp(-w dt) q``, the mean
    attitude is the weighted rotation mean, and
    ``Q = psd * [[dt^3/3, -dt^2/2], [-dt^2/2, dt]]``.
    """
    n = 6
    w_m = np.full(2 * n + 1, 1.0 / (2 * n))
    w_c = w_m.copy()
    w_m[0], w_c[0] = 0.0, 2.0
    chol = np.linalg.cholesky(p)
    offsets = np.zeros((2 * n + 1, n))
    for i in range(n):
        offsets[1 + i] = np.sqrt(n) * chol[:, i]
        offsets[1 + n + i] = -np.sqrt(n) * chol[:, i]
    points = [_mul(_exp(-(w + o[3:]) * dt), _mul(_exp(o[:3]), q)) for o in offsets]
    conjugate = np.array([1.0, -1.0, -1.0, -1.0])
    mean = points[0]
    for _ in range(100):
        shift = sum(w_m[k] * _log(_mul(points[k], mean * conjugate)) for k in range(2 * n + 1))
        mean = _mul(_exp(shift), mean)
        if np.linalg.norm(shift) < 1e-15:
            break
    dx = np.zeros((2 * n + 1, n))
    for k in range(2 * n + 1):
        dx[k, :3] = _log(_mul(points[k], mean * conjugate))
        dx[k, 3:] = offsets[k, 3:]
    p_pred = (dx.T * w_c) @ dx
    p_pred[:3, :3] += psd * dt**3 / 3.0 * np.eye(3)
    p_pred[:3, 3:] -= psd * dt**2 / 2.0 * np.eye(3)
    p_pred[3:, :3] -= psd * dt**2 / 2.0 * np.eye(3)
    p_pred[3:, 3:] += psd * dt * np.eye(3)
    return mean, w.copy(), 0.5 * (p_pred + p_pred.T)


def test_reference_update_reproduces_published_sequential_values() -> None:
    """The numpy reference gives the WIDE_* one-tick values of the sequential UKF test."""
    from GenADCS.tests.conformance.hardware.ADCS_subsystem.test_attitude_sequential_ukf import (
        WIDE_FES_MOUNT,
        WIDE_NADIR,
        WIDE_P0,
        WIDE_P_REF,
        WIDE_Q0,
        WIDE_Q_REF,
        WIDE_READINGS,
        WIDE_SUN,
        WIDE_W0,
        WIDE_W_REF,
    )

    q_pred, w_pred, p_pred = _reference_predict(WIDE_Q0, WIDE_W0, WIDE_P0, 1e-8, 1.0)
    sensors = [
        {"kind": "fine", "mount": IDENTITY, "target": WIDE_SUN,
         "bias": np.array([0.002, -0.001]), "noise": np.eye(2) * 1e-6,
         "reading": WIDE_READINGS[:2]},
        {"kind": "fine", "mount": WIDE_FES_MOUNT, "target": WIDE_NADIR,
         "bias": np.zeros(2), "noise": np.eye(2) * 4e-6, "reading": WIDE_READINGS[2:]},
    ]
    q, w, p = reference_update(q_pred, w_pred, p_pred, sensors)
    _same_rotation(q, WIDE_Q_REF, 1e-9)
    np.testing.assert_allclose(w, WIDE_W_REF, atol=1e-9)
    np.testing.assert_allclose(p, WIDE_P_REF, atol=1e-9)


def test_scene_has_sigma_points_outside_the_field_of_view() -> None:
    """Geometry check of the scene itself: valid readings, sigma points out of view."""
    angles = READINGS[3:5] - FSS_BIAS
    assert np.all(np.abs(angles) < FOV)
    assert np.all(np.abs(READINGS[5:7]) < FOV)
    np.testing.assert_allclose(np.rad2deg(angles), [55.0, 8.0], atol=0.1)
    spread = np.sqrt(6.0 * PRIOR_P[0, 0])
    outside = {"sun": 0, "earth": 0}
    for axis in range(3):
        for sign in (1.0, -1.0):
            q = _mul(_exp(sign * spread * np.eye(3)[axis]), PRIOR_Q)
            outside["sun"] += bool(np.any(np.abs(_angles(q, IDENTITY, SUN)) > FOV))
            outside["earth"] += bool(np.any(np.abs(_angles(q, FES_MOUNT, NADIR)) > FOV))
    assert outside["sun"] >= 2 and outside["earth"] >= 2


@pytest.mark.parametrize("filter_name", FILTERS)
def test_valid_fine_readings_are_fused_when_sigma_points_leave_fov(
    adcs_api: Any, filter_name: str
) -> None:
    step = _make_step(adcs_api, filter_name)
    q1, w1, p1 = step(PRIOR_Q, PRIOR_RATE, PRIOR_P, 0.0, READINGS)
    q1, w1, p1 = np.asarray(q1), np.asarray(w1), np.asarray(p1)

    # Independent reference: gyroscope, then Sun sensor, then Earth sensor.
    q_ref, w_ref, p_ref = reference_update(
        PRIOR_Q, PRIOR_RATE, PRIOR_P, _reference_sensors(READINGS)
    )
    _same_rotation(q1, q_ref, 1e-9)
    np.testing.assert_allclose(w1, w_ref, atol=1e-9)
    np.testing.assert_allclose(p1, p_ref, atol=1e-9)

    # Truth: one tick takes the attitude error from 0.39 rad to about 0.10 rad
    # and at least halves the largest attitude variance.
    assert _attitude_error(PRIOR_Q, TRUE_DCM) > 0.38
    assert _attitude_error(q1, TRUE_DCM) < 0.15
    assert np.linalg.eigvalsh(p1[:3, :3]).max() < 0.5 * PRIOR_P[0, 0]
    # The posterior is not overconfident: the squared attitude error in units
    # of its covariance (3 degrees of freedom) is below the 99% chi-square
    # value 11.34. It is 0.4 here; stacking both fine sensors on the prior
    # sigma points instead gives 28.
    error = _log(_mul(TRUE_Q, q1 * np.array([1.0, -1.0, -1.0, -1.0])))
    assert error @ np.linalg.solve(p1[:3, :3], error) < 11.34


@pytest.mark.parametrize("filter_name", FILTERS)
def test_reading_is_the_gate(adcs_api: Any, filter_name: str) -> None:
    """A sensor without a reading is not used; each one with a reading is."""
    step = _make_step(adcs_api, filter_name)
    for missing in (slice(3, 5), slice(5, 7), slice(3, 7)):
        readings = READINGS.copy()
        readings[missing] = np.nan
        q1, w1, p1 = step(PRIOR_Q, PRIOR_RATE, PRIOR_P, 0.0, readings)
        q_ref, w_ref, p_ref = reference_update(
            PRIOR_Q, PRIOR_RATE, PRIOR_P, _reference_sensors(readings)
        )
        _same_rotation(np.asarray(q1), q_ref, 1e-9)
        np.testing.assert_allclose(w1, w_ref, atol=1e-9)
        np.testing.assert_allclose(p1, p_ref, atol=1e-9)


ACQUISITION_TICKS = 30


def _acquisition_run(step: Any, use_fine: bool = True) -> tuple[list[float], np.ndarray, int]:
    """30 ticks of 1 s. Returns (attitude error per tick, final P, ticks that used a fine reading).

    The truth turns at a constant rate, ``A(t + dt) = Exp(-[w x] dt) A(t)``,
    which takes the Sun from 55 to 50 deg off boresight. Readings are the geometric
    angles plus seeded Gaussian noise.
    """
    rng = np.random.default_rng(20261212)
    rate = TRUE_RATE
    angle = np.linalg.norm(rate)
    k = _cross_matrix(rate / angle)
    step_dcm = np.eye(3) - np.sin(angle) * k + (1.0 - np.cos(angle)) * k @ k
    truth = TRUE_DCM.copy()
    q, w, p = PRIOR_Q, PRIOR_RATE, PRIOR_P
    errors: list[float] = []
    used = 0
    sigma = np.array([1e-4, 1e-4, 1e-4, 1e-3, 1e-3, 2e-3, 2e-3])
    for _ in range(ACQUISITION_TICKS):
        truth = step_dcm @ truth
        readings = _true_readings(truth, rate) + sigma * rng.standard_normal(7)
        assert np.all(np.abs(readings[3:5] - FSS_BIAS) < FOV)
        assert np.all(np.abs(readings[5:7]) < FOV)
        gyro_only = readings.copy()
        gyro_only[3:] = np.nan
        q_gyro, _, p_gyro = step(q, w, p, 1.0, gyro_only)
        q, w, p = step(q, w, p, 1.0, readings if use_fine else gyro_only)
        q, w, p = np.asarray(q), np.asarray(w), np.asarray(p)
        if not (
            np.allclose(q, q_gyro, atol=1e-12) and np.allclose(p, p_gyro, atol=1e-12)
        ):
            used += 1
        errors.append(_attitude_error(q, truth))
    return errors, p, used


@pytest.mark.parametrize("filter_name", FILTERS)
def test_acquisition_with_the_sun_near_the_fov_edge(adcs_api: Any, filter_name: str) -> None:
    """Gyroscope + fine Sun + fine Earth sensor acquire from a 0.4 rad prior."""
    step = _make_step(adcs_api, filter_name)
    errors, p_final, used = _acquisition_run(step)
    # Every tick has valid fine readings, and every tick uses them.
    assert used == ACQUISITION_TICKS
    # Truth: the sensors are good to 1 to 2 mrad per reading, so the attitude
    # error is at that level once the filter has acquired (0.9 mrad here).
    assert max(errors[-10:]) < 3e-3
    # The reported standard deviation agrees: under 3 mrad on every axis.
    assert np.sqrt(np.linalg.eigvalsh(p_final[:3, :3]).max()) < 3e-3
    # Without the fine sensors the error stays where it started.
    gyro_errors, _, _ = _acquisition_run(step, use_fine=False)
    assert min(gyro_errors) > 0.3


def test_zero_time_batched_prediction_preserves_a_known_attitude(adcs_api: Any) -> None:
    """With no elapsed time or observations, there is no process or measurement noise."""
    step = _make_step(adcs_api, "batched_ukf")
    missing = np.full_like(READINGS, np.nan)
    p0 = np.diag([0.0, 0.0, 0.0, 1e-4, 2e-4, 3e-4])
    for delta in ([0.0, 0.0, 0.0], [0.7, 0.5, -0.2], [1.0, -2.0, 2.0]):
        q0 = _mul(_exp(np.array(delta)), PRIOR_Q)
        q1, w1, p1 = step(q0, PRIOR_RATE, p0, 0.0, missing)
        _same_rotation(np.asarray(q1), q0, 1e-14)
        np.testing.assert_array_equal(w1, PRIOR_RATE)
        np.testing.assert_array_equal(p1, p0)


def test_zero_time_sequential_step_rejects_nonfinite_covariance(adcs_api: Any) -> None:
    """Skipping propagation must still validate the prior when all sensors are absent."""
    step = _make_step(adcs_api, "ukf")
    p0 = np.eye(6)
    p0[1, 0] = p0[0, 1] = np.nan
    with pytest.raises(ValueError, match="covariance must be finite"):
        step(PRIOR_Q, PRIOR_RATE, p0, 0.0, np.full_like(READINGS, np.nan))


# At this nearby unit quaternion a circular mean of identical angles can
# differ by one rounding step. The innovation must still be singular.
ROUNDOFF_Q = np.array([0.9159709167621041, 0.22585898054452858, -0.29036722251219554, 0.16022445707172883])


@pytest.mark.parametrize("filter_name", (*FILTERS, "ukf", "srukf"))
@pytest.mark.parametrize(
    "prior",
    [
        PRIOR_Q,
        ROUNDOFF_Q,
        np.array([-0.5231262652061762, 0.4446644088808595, 0.6269200440601327, 0.3682169638700999]),
        np.array([0.7239520361425937, 0.2905813539820898, -0.6250977100620507, -0.026622902886582086]),
    ],
    ids=["original", "roundoff", "zero-time", "cross-covariance"],
)
def test_skipped_fine_sensor_is_reported(
    adcs_api: Any,
    filter_name: str,
    prior: np.ndarray,
) -> None:
    """A fine sensor with a valid reading that cannot be used is skipped with a warning.

    With no attitude uncertainty and noiseless fine sensors the innovation
    covariance of each fine sensor is exactly zero. The gyroscope still
    updates the rate; the attitude must stay where it was, and each skipped
    sensor must be reported.
    """
    step = _make_step(adcs_api, filter_name, noiseless_fine=True)
    p0 = np.diag([0.0, 0.0, 0.0, 1e-4, 1e-4, 1e-4])
    with pytest.warns(RuntimeWarning) as caught:
        q1, w1, p1 = step(prior, PRIOR_RATE, p0, 0.0, READINGS)
    assert _skip_warnings(caught) == SKIPPED_FINE_SENSORS
    _same_rotation(np.asarray(q1), prior, 1e-12)
    np.testing.assert_allclose(np.asarray(p1)[:3, :3], 0.0, atol=1e-18)
    # Closed form for the gyroscope alone: gain P / (P + R) on each axis.
    gain = 1e-4 / (1e-4 + 1e-8)
    np.testing.assert_allclose(w1, PRIOR_RATE + gain * (READINGS[:3] - PRIOR_RATE), atol=1e-12)



@pytest.mark.parametrize("filter_name", ("augmented_ukf", "augmented_srukf"))
def test_known_attitude_still_allows_a_fine_sensor_bias_update(adcs_api: Any, filter_name: str) -> None:
    """A known attitude leaves a linear two-channel measurement of sensor bias."""
    config, sensors, kwargs = _sensors(adcs_api)
    config[1].estimate_bias = True
    cls = adcs_api.AugmentedAttitudeUKF if filter_name == "augmented_ukf" else adcs_api.AugmentedAttitudeSRUKF
    step = getattr(import_module(f"{adcs_api.__name__}.estimator.attitude_estimator"), f"step_{filter_name}")
    variance = 1e-4
    p = np.diag([0.0] * 6 + [variance] * 2)
    estimator = cls(PRIOR_Q, PRIOR_RATE, p, 1e-8, sensor_bias_psd=0.0)
    bias, psd, meta, bias_map, inertia = estimator.build_augmented_config(sensors=config)
    readings = np.full_like(READINGS, np.nan)
    readings[3:5] = READINGS[3:5]
    q, w, fitted, posterior = step(
        PRIOR_Q, PRIOR_RATE, bias, p, PSD, psd, meta, bias_map, inertia,
        np.zeros(3), np.zeros(3), 0.0, readings, sensors, **kwargs,
    )
    innovation = _wrap(readings[3:5] - _angles(PRIOR_Q, IDENTITY, SUN) - bias)
    gain = variance / (variance + FSS_NOISE[0, 0])
    _same_rotation(np.asarray(q), PRIOR_Q, 1e-12)
    np.testing.assert_allclose(w, PRIOR_RATE, atol=1e-14, rtol=0)
    np.testing.assert_allclose(fitted, bias + gain * innovation, atol=1e-12, rtol=0)
    np.testing.assert_allclose(np.asarray(posterior)[6:, 6:], gain * FSS_NOISE, atol=1e-14, rtol=0)


@pytest.mark.parametrize("filter_name", FILTERS)
def test_skipped_fine_sensor_is_reported_at_any_attitude(adcs_api: Any, filter_name: str) -> None:
    """The same singular case at eight other attitudes.

    Without attitude uncertainty every sigma point predicts the same two
    angles, so their mean must be exactly that pair and the deviations exactly
    zero. ``atan2(sum w sin z, sum w cos z)`` returns ``z`` only to rounding
    (for about four angles in ten it differs in the last bit), which left a
    nonzero innovation covariance of about 1e-32 that was not recognised as
    singular.
    """
    step = _make_step(adcs_api, filter_name, noiseless_fine=True)
    p0 = np.diag([0.0, 0.0, 0.0, 1e-4, 1e-4, 1e-4])
    rng = np.random.default_rng(416)
    gain = 1e-4 / (1e-4 + 1e-8)
    for _ in range(8):
        q0 = _mul(_exp(rng.uniform(-0.05, 0.05, 3)), PRIOR_Q)
        with pytest.warns(RuntimeWarning) as caught:
            q1, w1, p1 = step(q0, PRIOR_RATE, p0, 0.0, READINGS)
        assert _skip_warnings(caught) == SKIPPED_FINE_SENSORS
        _same_rotation(np.asarray(q1), q0, 1e-12)
        np.testing.assert_allclose(np.asarray(p1)[:3, :3], 0.0, atol=1e-18)
        np.testing.assert_allclose(
            w1, PRIOR_RATE + gain * (READINGS[:3] - PRIOR_RATE), atol=1e-12
        )


@pytest.mark.parametrize("filter_name", FILTERS)
def test_reported_angle_can_exceed_nominal_fov(adcs_api: Any, filter_name: str) -> None:
    """Visibility is decided before adding the fixed bias and noise."""
    readings = READINGS.copy()
    readings[3] = np.deg2rad(60.05)
    readings[5:] = np.nan
    assert readings[3] - FSS_BIAS[0] < FOV[0] < readings[3]
    # At the other channel's nominal reading this direction is visible.
    step = _make_step(adcs_api, filter_name)
    q, w, p = step(PRIOR_Q, PRIOR_RATE, PRIOR_P, 0.0, readings)
    expected, rate, cov = reference_update(
        PRIOR_Q, PRIOR_RATE, PRIOR_P, _reference_sensors(readings)
    )
    _same_rotation(np.asarray(q), expected, 1e-9)
    np.testing.assert_allclose(w, rate, atol=1e-9)
    np.testing.assert_allclose(p, cov, atol=1e-9)
    # Clipping would change the correction by a detectable amount.
    readings[3] = FOV[0]
    clipped, _, _ = reference_update(
        PRIOR_Q, PRIOR_RATE, PRIOR_P, _reference_sensors(readings)
    )
    assert _attitude_error(expected, _dcm(clipped)) > 1e-5
