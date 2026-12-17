"""Default sigma-point tuning of the unscented filters, alpha = 1, beta = 2.

``AttitudeSequentialUKF``, ``AttitudeSequentialSRUKF`` and ``AttitudeBatchedUKF``
(n = 6) default to ``kappa=0.0``. ``AugmentedAttitudeUKF`` and
``AugmentedAttitudeSRUKF`` default to ``kappa=None``, which means 3 - n for their
own n. Python, C++ and Rust.

With the augmented default, n + kappa = 3. Before any chart limit, the sigma
points sit at sqrt(3) standard deviations for every n, the mean weight of the centre point is 1 - n/3 and its covariance
weight is 3 - n/3. For n > 9 that covariance weight is negative. The last
tests pin what the filters do then, with 12 states (gyroscope bias and
magnetometer bias): the square-root filter equals the UKF and no covariance is
indefinite.

Expected values do not come from any GenADCS backend: ``reference_update`` is
a scaled unscented update written out in numpy for the state
``[attitude error, rate, gyroscope bias, magnetometer bias]``.
"""

from importlib import import_module
from typing import Any, cast

import numpy as np
import pytest

from GenADCS.backends.python.environment import IGRF14, Environment
from GenADCS.backends.python.environment.ephemeris import EphemerisModel
from GenADCS.backends.python.hardware.ADCS_subsystem.sensors import (
    Gyroscope,
    Magnetometer,
    Sensor,
)
from GenADCS.backends.python.hardware.ADCS_subsystem.sensors.sensor_sampling import (
    prepare_sensors,
)

IDENTITY = np.array([1.0, 0.0, 0.0, 0.0])
PSD = np.eye(3) * 1e-10
GYRO_SIGMA = 1e-4
MAG_SIGMA = 5e-3
FIELD = np.array([0.3, 0.2, 1.0]) / np.linalg.norm([0.3, 0.2, 1.0])
REFERENCES = np.array([FIELD, [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])

# --------------------------------------------------------------------------
# Independent numpy model. q is Hamilton, scalar first, inertial to body.
# --------------------------------------------------------------------------


def _cross_matrix(v: np.ndarray) -> np.ndarray:
    return np.array([[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]])


def _dcm(q: np.ndarray) -> np.ndarray:
    q = q / np.linalg.norm(q)
    s, v = q[0], q[1:]
    return (s * s - v @ v) * np.eye(3) + 2.0 * np.outer(v, v) + 2.0 * s * _cross_matrix(v)


def _exp(v: np.ndarray) -> np.ndarray:
    angle = float(np.linalg.norm(v))
    if angle < 1e-12:
        return np.concatenate(([1.0], 0.5 * v))
    return np.concatenate(([np.cos(0.5 * angle)], np.sin(0.5 * angle) * v / angle))


def _log(q: np.ndarray) -> np.ndarray:
    q = q / np.linalg.norm(q)
    if q[0] < 0.0:
        q = -q
    norm = float(np.linalg.norm(q[1:]))
    if norm < 1e-15:
        return 2.0 * q[1:]
    return 2.0 * np.arctan2(norm, q[0]) * q[1:] / norm


def _mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.concatenate(
        (
            [a[0] * b[0] - a[1:] @ b[1:]],
            a[0] * b[1:] + b[0] * a[1:] + np.cross(a[1:], b[1:]),
        )
    )


def _left_jacobian(v: np.ndarray) -> np.ndarray:
    t = float(np.linalg.norm(v))
    k = _cross_matrix(v)
    if t < 1e-8:
        return np.eye(3) + 0.5 * k
    return np.eye(3) + (1.0 - np.cos(t)) / t**2 * k + (t - np.sin(t)) / t**3 * k @ k


def default_weights(n: int) -> tuple[float, np.ndarray, np.ndarray]:
    """(gamma, mean weights, covariance weights) for alpha = 1, beta = 2, kappa = 3 - n."""
    w_m = np.full(2 * n + 1, 1.0 / 6.0)
    w_c = w_m.copy()
    w_m[0] = 1.0 - n / 3.0
    w_c[0] = 3.0 - n / 3.0
    return np.sqrt(3.0), w_m, w_c


def reference_update(
    q: np.ndarray,
    x: np.ndarray,
    p: np.ndarray,
    gyro: np.ndarray | None,
    mag: np.ndarray,
    *,
    alpha: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Gyroscope update (if a reading is given), then magnetometer update.

    ``x`` is ``[rate]`` (n = 6) or ``[rate, gyroscope bias, magnetometer bias]``
    (n = 12); the error state is ``[rotation vector, x]`` with
    ``q_true = Exp(d) q``. Sigma points ``+-alpha sqrt(3) L_i`` from ``P = L L^T``,
    the scaled unscented weights for kappa = 3 - n, ``K = P_xz P_zz^-1`` and the reset
    ``J_l(d)`` of the attitude block after each sensor.
    """
    n = p.shape[0]
    biased = n == 12
    gamma = alpha * np.sqrt(3.0)
    w_m = np.full(2 * n + 1, 0.5 / gamma**2)
    w_m[0] = 1.0 - n / gamma**2
    w_c = w_m.copy()
    w_c[0] += 3.0 - alpha**2
    for kind, reading in (("gyro", gyro), ("mag", mag)):
        if reading is None:
            continue
        chol = np.linalg.cholesky(p)
        offsets = np.zeros((2 * n + 1, n))
        for i in range(n):
            offsets[1 + i] = gamma * chol[:, i]
            offsets[1 + n + i] = -gamma * chol[:, i]
        z = np.empty((2 * n + 1, 3))
        for k, o in enumerate(offsets):
            xk = x + o[3:]
            if kind == "gyro":
                z[k] = xk[:3] + (xk[3:6] if biased else 0.0)
            else:
                z[k] = _dcm(_mul(_exp(o[:3]), q)) @ FIELD + (xk[6:9] if biased else 0.0)
        mean = w_m @ z
        dz = z - mean
        sigma = GYRO_SIGMA if kind == "gyro" else MAG_SIGMA
        p_zz = (dz.T * w_c) @ dz + np.eye(3) * sigma**2
        p_xz = (offsets.T * w_c) @ dz
        gain = p_xz @ np.linalg.inv(p_zz)
        delta = gain @ (reading - mean)
        q = _mul(_exp(delta[:3]), q)
        q = q / np.linalg.norm(q)
        x = x + delta[3:]
        reset = np.eye(n)
        reset[:3, :3] = _left_jacobian(delta[:3])
        p = reset @ (p - gain @ p_zz @ gain.T) @ reset.T
        p = 0.5 * (p + p.T)
    return q, x, p


# --------------------------------------------------------------------------
# Scene: a 0.4 rad prior and readings 0.35 rad away from it.
# --------------------------------------------------------------------------

TRUE_Q = np.array([0.82, 0.31, -0.42, 0.23]) / np.linalg.norm([0.82, 0.31, -0.42, 0.23])
TRUE_RATE = np.array([0.010, -0.006, 0.008])
TRUE_GYRO_BIAS = np.array([0.002, -0.003, 0.001])
TRUE_MAG_BIAS = np.array([0.015, 0.010, -0.020])
PRIOR_ERROR = np.array([0.20, -0.25, 0.15])
PRIOR_Q = _mul(_exp(-PRIOR_ERROR), TRUE_Q)
PRIOR_RATE = TRUE_RATE + np.array([0.004, 0.002, -0.006])
PRIOR_VARIANCES = np.array([0.16] * 3 + [1e-4] * 3 + [9e-6] * 3 + [4e-4] * 3)
GYRO_READING = TRUE_RATE + TRUE_GYRO_BIAS + np.array([1e-4, -5e-5, 8e-5])
MAG_READING = _dcm(TRUE_Q) @ FIELD + TRUE_MAG_BIAS + np.array([4e-3, -6e-3, 3e-3])


# --------------------------------------------------------------------------
# Backend plumbing.
# --------------------------------------------------------------------------


def _backend_name(adcs_api: Any) -> str:
    return adcs_api.__name__.split(".")[2]


def _sensors(adcs_api: Any, with_gyro: bool, estimate_bias: bool) -> tuple[list[Any], Any, str]:
    """(sensors for build_augmented_config, sensors for the kernels, name of the field keyword)."""
    if _backend_name(adcs_api) == "cpp":
        sensor_cls = import_module(
            "GenADCS.backends.cpp.hardware.ADCS_subsystem.estimator.attitude_estimator._attitude_estimator"
        ).Sensor
        out = []
        if with_gyro:
            gyro = sensor_cls()
            gyro.code = 0
            gyro.offset = 0
            gyro.noise_cholesky = np.eye(3) * GYRO_SIGMA
            gyro.estimate_bias = estimate_bias
            out.append(gyro)
        mag = sensor_cls()
        mag.code = 1
        mag.offset = 3 if with_gyro else 0
        mag.noise_cholesky = np.eye(3) * MAG_SIGMA
        mag.saturation = 10.0
        mag.reference = FIELD
        mag.estimate_bias = estimate_bias
        out.append(mag)
        return out, out, "mag_field_i"
    python_sensors: list[Any] = []
    if with_gyro:
        python_sensors.append(
            Gyroscope(
                np.zeros(3), IDENTITY, IDENTITY, 10.0, np.eye(3) * GYRO_SIGMA**2, np.zeros(3),
                estimate_bias=estimate_bias,
            )
        )
    python_sensors.append(
        Magnetometer(
            np.zeros(3), IDENTITY, IDENTITY, 10.0, np.eye(3) * MAG_SIGMA**2, np.zeros(3),
            estimate_bias=estimate_bias,
        )
    )
    prepared = prepare_sensors(
        cast(list[Sensor], python_sensors),
        Environment(ephemeris=cast(EphemerisModel, object()), magnetic_field=IGRF14()),
    )
    return python_sensors, prepared, "references"


def _six_state_step(adcs_api: Any, filter_name: str) -> Any:
    """``step(q, w, p, dt, mag_reading, **tuning) -> (q, w, p)``, magnetometer only."""
    name = _backend_name(adcs_api)
    _, step_sensors, _ = _sensors(adcs_api, with_gyro=False, estimate_bias=False)
    if name == "python":
        module_name = {
            "ukf": "attitude_sequential_ukf",
            "srukf": "attitude_sequential_srukf",
            "batched_ukf": "attitude_batched_ukf",
        }[filter_name]
        kernel = import_module(
            "GenADCS.backends.python.hardware.ADCS_subsystem.estimator.attitude_estimator."
            + module_name
        ).step
        kwargs: dict[str, Any] = {"references": REFERENCES}
    elif name == "cpp":
        kernel = getattr(
            import_module(
                "GenADCS.backends.cpp.hardware.ADCS_subsystem.estimator.attitude_estimator._attitude_estimator"
            ),
            filter_name + "_step",
        )
        kwargs = {}
    else:
        kernel = getattr(
            import_module(
                "GenADCS.backends.rust.hardware.ADCS_subsystem.estimator.attitude_estimator"
            ),
            filter_name + "_step",
        )
        kwargs = {"references": REFERENCES}

    def step(q: Any, w: Any, p: Any, dt: float, reading: Any, **tuning: float) -> Any:
        return tuple(
            np.asarray(v)
            for v in kernel(q, w, p, PSD, dt, reading, step_sensors, **kwargs, **tuning)
        )

    return step


def _twelve_state_step(adcs_api: Any, filter_name: str) -> Any:
    """``step(q, w, aug, p, dt, readings, **tuning) -> (q, w, aug, p)`` with both biases estimated."""
    config_sensors, step_sensors, field_keyword = _sensors(
        adcs_api, with_gyro=True, estimate_bias=True
    )
    module = import_module(f"{adcs_api.__name__}.estimator.attitude_estimator")
    if filter_name == "augmented_ukf":
        estimator_cls, kernel = adcs_api.AugmentedAttitudeUKF, module.step_augmented_ukf
    else:
        estimator_cls, kernel = adcs_api.AugmentedAttitudeSRUKF, module.step_augmented_srukf
    estimator = estimator_cls(PRIOR_Q, PRIOR_RATE, np.diag(PRIOR_VARIANCES), 1e-10)
    assert estimator.kappa == -9.0
    aug_state, aug_psd, aug_meta, bias_map, inertia = estimator.build_augmented_config(
        sensors=config_sensors
    )
    assert aug_state.size == 6

    def step(
        q: Any, w: Any, aug: Any, p: Any, dt: float, readings: Any,
        *, reference: np.ndarray = FIELD, **tuning: float,
    ) -> Any:
        if field_keyword == "references":
            field = REFERENCES.copy()
            field[0] = reference
        else:
            field = reference
            step_sensors[-1].reference = reference
        return tuple(
            np.asarray(v)
            for v in kernel(
                q, w, aug, p, PSD, aug_psd, aug_meta, bias_map, inertia,
                np.zeros(3), np.zeros(3), dt, readings, step_sensors,
                **{field_keyword: field}, **tuning,
            )
        )

    return step


def _rotation_angle(q_a: np.ndarray, q_b: np.ndarray) -> float:
    return float(np.linalg.norm(_log(_mul(q_a, q_b * np.array([1.0, -1.0, -1.0, -1.0])))))


# --------------------------------------------------------------------------
# Tests.
# --------------------------------------------------------------------------


def test_augmented_default_weights_are_the_scaled_transform_with_kappa_3_minus_n() -> None:
    """Numpy only: lambda = alpha^2 (n + kappa) - n with alpha = 1, beta = 2, kappa = 3 - n."""
    for n in (6, 9, 12, 16):
        alpha, beta, kappa = 1.0, 2.0, 3.0 - n
        lam = alpha**2 * (n + kappa) - n
        gamma, w_m, w_c = default_weights(n)
        assert gamma == pytest.approx(np.sqrt(n + lam))
        assert w_m[0] == pytest.approx(lam / (n + lam))
        assert w_c[0] == pytest.approx(lam / (n + lam) + 1.0 - alpha**2 + beta)
        assert w_m[1] == pytest.approx(0.5 / (n + lam))
        assert w_m.sum() == pytest.approx(1.0)
        # The centre covariance weight changes sign at n = 9.
        assert (w_c[0] > 0.0) == (n < 9)
        # Fourth moment of one coordinate at unit variance: 3, as for a Gaussian.
        assert 2.0 * w_m[1] * gamma**4 == pytest.approx(3.0)


def test_constructor_defaults(adcs_api: Any) -> None:
    args = (IDENTITY, np.zeros(3), np.eye(6) * 0.1, 1e-5)
    # Six-state filters: kappa = 0. Augmented filters with n = 6 (no blocks): 3 - n = -3.
    for cls, expected in (
        (adcs_api.AttitudeSequentialUKF, 0.0),
        (adcs_api.AttitudeSequentialSRUKF, 0.0),
        (adcs_api.AttitudeBatchedUKF, 0.0),
        (adcs_api.AugmentedAttitudeUKF, -3.0),
        (adcs_api.AugmentedAttitudeSRUKF, -3.0),
    ):
        estimator = cls(*args)
        assert (estimator.alpha, estimator.beta, estimator.kappa) == (1.0, 2.0, expected)
        np.testing.assert_array_equal(estimator.ukf_params[:3], [1.0, 2.0, expected])
        # An explicit number is used as given.
        assert cls(*args, kappa=-3.0).kappa == -3.0
        assert cls(*args, kappa=0.0).kappa == 0.0
        assert cls(*args, alpha=0.5, beta=1.5, kappa=1.0).ukf_params[2] == 1.0

    for cls in (adcs_api.AugmentedAttitudeUKF, adcs_api.AugmentedAttitudeSRUKF):
        for n in (9, 12, 21):
            estimator = cls(IDENTITY, np.zeros(3), np.eye(n) * 0.1, 1e-5)
            assert estimator.kappa == 3.0 - n
            assert cls(IDENTITY, np.zeros(3), np.eye(n) * 0.1, 1e-5, kappa=None).kappa == 3.0 - n
            assert cls(IDENTITY, np.zeros(3), np.eye(n) * 0.1, 1e-5, kappa=0.0).kappa == 0.0


@pytest.mark.parametrize("filter_name", ("ukf", "srukf", "batched_ukf"))
def test_six_state_kernel_default_is_kappa_zero(adcs_api: Any, filter_name: str) -> None:
    step = _six_state_step(adcs_api, filter_name)
    p0 = np.diag(PRIOR_VARIANCES[:6])
    default = step(PRIOR_Q, PRIOR_RATE, p0, 0.0, MAG_READING)
    zero = step(PRIOR_Q, PRIOR_RATE, p0, 0.0, MAG_READING, alpha=1.0, beta=2.0, kappa=0.0)
    for a, b in zip(default, zero):
        np.testing.assert_array_equal(a, b)
    # kappa = 3 - n = -3 gives a different answer from this prior, and matches numpy.
    three = step(PRIOR_Q, PRIOR_RATE, p0, 0.0, MAG_READING, alpha=1.0, beta=2.0, kappa=-3.0)
    assert _rotation_angle(default[0], three[0]) > 1e-3
    q_ref, x_ref, p_ref = reference_update(PRIOR_Q, PRIOR_RATE, p0, None, MAG_READING)
    assert _rotation_angle(three[0], q_ref) < 1e-9
    np.testing.assert_allclose(three[1], x_ref, atol=1e-10)
    np.testing.assert_allclose(three[2], p_ref, atol=1e-9)


@pytest.mark.parametrize("filter_name", ("augmented_ukf", "augmented_srukf"))
@pytest.mark.parametrize("kappa", (-12.0, np.nan))
def test_zero_time_without_readings_still_validates_tuning(
    adcs_api: Any, filter_name: str, kappa: float
) -> None:
    # No sensor correction will generate sigma points. The twelve-state
    # transform still requires a finite, positive alpha**2 * (12 + kappa).
    step = _twelve_state_step(adcs_api, filter_name)
    with pytest.raises(ValueError, match="kappa"):
        step(
            PRIOR_Q, PRIOR_RATE, np.zeros(6), np.diag(PRIOR_VARIANCES),
            0.0, np.full(6, np.nan), kappa=kappa,
        )


@pytest.mark.parametrize("filter_name", ("augmented_ukf", "augmented_srukf"))
def test_twelve_state_default_has_a_negative_centre_weight_and_matches_numpy(
    adcs_api: Any, filter_name: str
) -> None:
    assert default_weights(12)[2][0] == -1.0
    step = _twelve_state_step(adcs_api, filter_name)
    p0 = np.diag(PRIOR_VARIANCES)
    readings = np.concatenate((GYRO_READING, MAG_READING))
    default = step(PRIOR_Q, PRIOR_RATE, np.zeros(6), p0, 0.0, readings)
    explicit = step(
        PRIOR_Q, PRIOR_RATE, np.zeros(6), p0, 0.0, readings, alpha=1.0, beta=2.0, kappa=-9.0
    )
    for a, b in zip(default, explicit):
        np.testing.assert_array_equal(a, b)
    previous = step(
        PRIOR_Q, PRIOR_RATE, np.zeros(6), p0, 0.0, readings, alpha=1.0, beta=2.0, kappa=0.0
    )
    assert _rotation_angle(default[0], previous[0]) > 1e-3

    q_ref, x_ref, p_ref = reference_update(
        PRIOR_Q, np.concatenate((PRIOR_RATE, np.zeros(6))), p0, GYRO_READING, MAG_READING
    )
    q1, w1, aug1, p1 = default
    assert _rotation_angle(q1, q_ref) < 1e-8
    np.testing.assert_allclose(np.concatenate((w1, aug1)), x_ref, atol=1e-9)
    np.testing.assert_allclose(p1, p_ref, atol=1e-8 * np.abs(p_ref).max(), rtol=1e-6)
    np.testing.assert_allclose(p1, p1.T, atol=1e-15)
    assert np.linalg.eigvalsh(p1).min() > 0.0
    assert np.linalg.eigvalsh(p_ref).min() > 0.0


def test_twelve_state_acquisition_keeps_the_covariance_positive_definite(adcs_api: Any) -> None:
    """40 ticks from a 0.8 rad prior, 5 seeds, default tuning (centre covariance weight -1).

    Truth and readings are numpy: constant rate, constant biases, Gaussian noise.
    At every tick the covariance of both filters is positive definite and the
    square-root filter equals the UKF. With one vector sensor and two unknown
    biases the attitude is not acquired within these 40 ticks (22 to 79 deg
    off at the end); the test is about the covariance, not the accuracy.
    """
    ukf = _twelve_state_step(adcs_api, "augmented_ukf")
    srukf = _twelve_state_step(adcs_api, "augmented_srukf")
    variances = PRIOR_VARIANCES.copy()
    variances[:3] = 0.64
    worst_attitude, worst_covariance = 0.0, 0.0
    for seed in range(5):
        rng = np.random.default_rng(4200 + seed)
        q_true = TRUE_Q.copy()
        q0 = _mul(_exp(-0.8 * rng.normal(size=3)), q_true)
        w0 = TRUE_RATE - 0.01 * rng.normal(size=3)
        states = [
            (q0, w0, np.zeros(6), np.diag(variances)),
            (q0, w0, np.zeros(6), np.diag(variances)),
        ]
        for _ in range(40):
            q_true = _mul(_exp(-TRUE_RATE), q_true)
            readings = np.concatenate(
                (
                    TRUE_RATE + TRUE_GYRO_BIAS + GYRO_SIGMA * rng.normal(size=3),
                    _dcm(q_true) @ FIELD + TRUE_MAG_BIAS + MAG_SIGMA * rng.normal(size=3),
                )
            )
            states = [
                step(*state, 1.0, readings) for step, state in zip((ukf, srukf), states)
            ]
            (q_u, w_u, aug_u, p_u), (q_s, w_s, aug_s, p_s) = states
            assert np.all(np.isfinite(p_u)) and np.all(np.isfinite(p_s))
            assert np.linalg.eigvalsh(0.5 * (p_u + p_u.T)).min() > 0.0
            assert np.linalg.eigvalsh(0.5 * (p_s + p_s.T)).min() > 0.0
            np.testing.assert_allclose(w_u, w_s, rtol=0.0, atol=1e-9)
            np.testing.assert_allclose(aug_u, aug_s, rtol=0.0, atol=1e-9)
            worst_attitude = max(worst_attitude, _rotation_angle(q_u, q_s))
            worst_covariance = max(
                worst_covariance, float(np.abs(p_u - p_s).max() / np.abs(p_u).max())
            )
    # Measured on the three backends: 2e-12 rad and 2e-12 at most, and a smallest
    # eigenvalue of 5e-10.
    assert worst_attitude < 1e-9
    assert worst_covariance < 1e-9


@pytest.mark.parametrize("filter_name", ["augmented_ukf", "augmented_srukf"])
@pytest.mark.parametrize("sigma,kappa", [(0.8, 0.0), (1.5, -9.0)])
def test_chart_limit_preserves_joint_covariance(
    adcs_api: Any, filter_name: str, sigma: float, kappa: float
) -> None:
    """A nearly instantaneous prediction without readings must preserve P.

    Clipping only the rotation used to lose variance and correlations even in
    this limit. Use positive dt because zero skips prediction altogether.
    """
    step = _twelve_state_step(adcs_api, filter_name)
    factor = np.diag(np.sqrt(PRIOR_VARIANCES))
    factor[:3, :3] = np.eye(3) * sigma
    # Link one large rotation to rate and both bias blocks.
    factor[3, 0], factor[7, 0], factor[11, 0] = 0.003, -0.001, 0.008
    prior = factor @ factor.T
    scale = np.sqrt(np.diag(prior))
    _, _, _, predicted = step(
        TRUE_Q, np.zeros(3), np.zeros(6), prior.copy(), 1e-10, np.full(6, np.nan), kappa=kappa
    )
    np.testing.assert_allclose((predicted - prior) / np.outer(scale, scale), 0.0, atol=1e-8)


@pytest.mark.parametrize("filter_name", ["augmented_ukf", "augmented_srukf"])
@pytest.mark.parametrize("kappa", [0.0, -9.0])
def test_twelve_state_tracking_with_turning_reference(
    adcs_api: Any, filter_name: str, kappa: float
) -> None:
    """Both tunings track the same independently generated truth and sensor noise."""
    step = _twelve_state_step(adcs_api, filter_name)
    truth = TRUE_Q.copy()
    state = (PRIOR_Q.copy(), PRIOR_RATE.copy(), np.zeros(6), np.diag(PRIOR_VARIANCES))
    rng = np.random.default_rng(418)
    for tick in range(1, 121):
        truth = _mul(_exp(-TRUE_RATE), truth)
        field = _dcm(_exp(np.array([0.0, 0.01 * tick, 0.0]))) @ FIELD
        readings = np.concatenate(
            (
                TRUE_RATE + TRUE_GYRO_BIAS + GYRO_SIGMA * rng.normal(size=3),
                _dcm(truth) @ field + TRUE_MAG_BIAS + MAG_SIGMA * rng.normal(size=3),
            )
        )
        state = step(*state, 1.0, readings, reference=field, kappa=kappa)
        assert np.linalg.eigvalsh(state[3]).min() > 0.0
    q, rate, biases, _ = state
    assert _rotation_angle(q, truth) < np.deg2rad(2.0)
    assert np.linalg.norm(rate - TRUE_RATE) < 5e-4
    assert np.linalg.norm(biases[:3] - TRUE_GYRO_BIAS) < 5e-4
    assert np.linalg.norm(biases[3:] - TRUE_MAG_BIAS) < 0.01


@pytest.mark.parametrize(
    "filter_name", ("ukf", "srukf", "batched_ukf", "augmented_ukf", "augmented_srukf")
)
@pytest.mark.parametrize("spread", (0.99, 1.01))
def test_magnetometer_update_across_chart_limit(
    adcs_api: Any, filter_name: str, spread: float
) -> None:
    """Check a nonlinear measurement against explicit NumPy points just inside and outside the cap."""
    n = 12 if filter_name.startswith("augmented") else 6
    variances = PRIOR_VARIANCES[:n].copy()
    # For kappa = 3 - n the unscaled attitude radius is sqrt(3) * sigma.
    variances[0] = (spread * 2.0 * np.arcsin(0.95)) ** 2 / 3.0
    prior = np.diag(variances)
    if n == 12:
        step = _twelve_state_step(adcs_api, filter_name)
        readings = np.concatenate((np.full(3, np.nan), MAG_READING))
        q, w, extra, p = step(PRIOR_Q, PRIOR_RATE, np.zeros(6), prior.copy(), 0.0, readings)
        x = np.concatenate((w, extra))
    else:
        plain_step = _six_state_step(adcs_api, filter_name)
        q, x, p = plain_step(PRIOR_Q, PRIOR_RATE, prior.copy(), 0.0, MAG_READING, kappa=-3.0)
    q_ref, x_ref, p_ref = reference_update(
        PRIOR_Q,
        np.r_[PRIOR_RATE, np.zeros(n - 6)],
        prior,
        None,
        MAG_READING,
        alpha=min(1.0, 1.0 / spread),
    )
    assert _rotation_angle(q, q_ref) < 1e-9
    np.testing.assert_allclose(x, x_ref, atol=1e-12)
    np.testing.assert_allclose(p, p_ref, atol=1e-10)


@pytest.mark.parametrize("kind", ("ukf", "srukf"))
def test_inertia_floor_on_prediction_points(adcs_api: Any, kind: str) -> None:
    """Only the negative Jxx sigma point passes the floor. Its weight is 1/6."""
    module = import_module(f"{adcs_api.__name__}.estimator.attitude_estimator")
    predict = getattr(module, f"predict_augmented_{kind}")
    state = np.array([2e-5, 3e-5, 3e-5, 0.0, 0.0, 0.0])
    prior = np.eye(12) * 1e-16
    prior[6, 6] = prior[7, 7] = 1e-10
    _, _, inertia, _ = predict(
        IDENTITY,
        np.zeros(3),
        state.copy(),
        prior,
        PSD,
        np.zeros(6),
        np.array([0, 1, 0, 0, 6, 0, 6, 6]),
        np.eye(3),
        np.zeros(3),
        np.zeros(3),
        np.full(3, np.nan),
        0.01,
    )
    expected = state.copy()
    expected[0] += (1e-5 - (state[0] - np.sqrt(3.0) * 1e-5)) / 6.0
    np.testing.assert_allclose(inertia, expected, rtol=0, atol=1e-17)


@pytest.mark.parametrize("kind", ("mekf", "ukf", "srukf"))
def test_inertia_floor_after_gyro_correction(adcs_api: Any, kind: str) -> None:
    """Cross-covariance moves Jxx below the floor and Jyy above it."""
    module = import_module(f"{adcs_api.__name__}.estimator.attitude_estimator")
    step = getattr(module, "step_augmented" if kind == "mekf" else f"step_augmented_{kind}")
    _, sensors, _ = _sensors(adcs_api, with_gyro=True, estimate_bias=False)
    state = np.array([2e-5, 2e-5, 2e-5, 0.0, 0.0, 0.0])
    prior = np.diag([1e-4] * 6 + [1e-11] * 6)
    prior[3, 6] = prior[6, 3] = 1e-8
    prior[4, 7] = prior[7, 4] = 1e-8
    readings = np.array([-0.15, 0.05, 0.0, np.nan, np.nan, np.nan])
    kwargs = {"references": REFERENCES} if _backend_name(adcs_api) == "python" else {}
    _, _, inertia, _ = step(
        IDENTITY,
        np.zeros(3),
        state.copy(),
        prior,
        PSD,
        np.zeros(6),
        np.array([0, 1, 0, 0, 6, 0, 6, 6]),
        np.full((2, 2), -1),
        np.eye(3),
        np.zeros(3),
        np.zeros(3),
        0.0,
        readings,
        sensors,
        **kwargs,
    )
    expected = state.copy()
    expected[0] = 1e-5
    expected[1] += 1e-8 * readings[1] / (1e-4 + GYRO_SIGMA**2)
    np.testing.assert_allclose(inertia, expected, rtol=0, atol=1e-17)
