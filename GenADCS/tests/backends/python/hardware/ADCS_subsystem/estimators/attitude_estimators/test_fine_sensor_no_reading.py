"""No-reading (non-detection) update kernels of the fine Sun and fine Earth sensors.

Expected values are independent of the code under test: ``scipy.stats.truncnorm``
for the truncated normal moments (quadrature of the density far in the tail, where
``truncnorm`` loses digits), the sensor rule ``|atan2(x, z)| <= f0`` and
``|atan2(y, z)| <= f1`` for the field of view, and the angle to the nearest of
its four bounding planes. The filter update itself is checked against a
separate numpy implementation and a sampled posterior in
``GenADCS/tests/conformance/hardware/ADCS_subsystem/estimators/
test_fine_sensor_no_reading_update.py``.
"""

from math import inf, pi

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.stats import truncnorm

from GenADCS.backends.python.hardware.ADCS_subsystem.estimator.attitude_estimator import (
    AttitudeBatchedUKF,
    AttitudeSequentialSRUKF,
    AttitudeSequentialUKF,
)
from GenADCS.backends.python.hardware.ADCS_subsystem.estimator.attitude_estimator.censored_measurement import (
    EXACT_SIGMAS,
    SURPRISE_SIGMAS,
    non_detection_moments,
    truncated_gaussian_moments,
)
from GenADCS.backends.python.hardware.ADCS_subsystem.estimator.attitude_estimator.direction_updates import (
    non_detection_sigma_terms,
    non_detection_valid,
    outside_fov_angle,
)
from GenADCS.backends.python.hardware.ADCS_subsystem.estimator.runtime import (
    EstimatorTable,
    prepare_ukf_params,
    update_estimator,
)
from GenADCS.backends.python.hardware.ADCS_subsystem.sensors.sensor_config import SensorConfig

IDENTITY = np.array([1.0, 0.0, 0.0, 0.0])
HALF = pi / 3.0


def _config(kind=5, fov=(HALF, HALF), enabled=True):
    one = lambda *shape: np.zeros((1, *shape))  # noqa: E731
    chol = one(6, 6)
    chol[0, :2, :2] = np.eye(2) * 1e-3
    counts = np.zeros(8, dtype=np.int64)
    counts[kind] = 2
    # A SensorConfig, as the simulation passes: compiled (JIT) code reads its fields by name.
    return SensorConfig(
        np.array([kind], dtype=np.int64), IDENTITY[None].copy(), IDENTITY[None].copy(),
        one(6), chol, one(3), np.array([fov], dtype=float), one(3),
        np.array([enabled]), np.zeros(1, dtype=np.int64), counts, np.zeros(8, dtype=np.int64),
    )


def _references(direction, lit=1.0):
    return np.array([np.zeros(3), direction, direction, [lit, 0.0, 0.0]], dtype=float)


def _tail_moments(a: float) -> tuple[float, float]:
    """Mean and variance of a standard normal ``x`` given ``x >= a``, by quadrature.

    With ``x = a + t`` the density is proportional to ``exp(-a t - t^2 / 2)``,
    ``t >= 0``, which neither underflows nor cancels far in the tail. Agrees with
    ``scipy.stats.truncnorm`` to 6e-12 (variance) up to ``a = 8``.
    """
    moments = [
        quad(
            lambda t, k=k: t**k * np.exp(-a * t - 0.5 * t * t), 0.0, inf, epsabs=0.0, epsrel=1e-13
        )[0]
        for k in range(3)
    ]
    shift = moments[1] / moments[0]
    return a + shift, moments[2] / moments[0] - shift * shift


@pytest.mark.parametrize("sigma", [1e-3, 0.3, 20.0])
@pytest.mark.parametrize("a", [-8.0, -3.0, -0.5, 0.0, 0.7, 2.0, 2.99, 3.01, 5.0, 12.0, 37.0])
def test_truncated_moments_match_scipy(sigma: float, a: float) -> None:
    mean = 0.4
    lower = mean + a * sigma
    expected, variance = truncated_gaussian_moments(mean, sigma * sigma, lower)
    if a < 10.0:
        ref_mean, ref_variance = truncnorm.stats(a, inf, loc=mean, scale=sigma, moments="mv")
        ref_mean, ref_variance = float(ref_mean), float(ref_variance)
        # truncnorm's own variance error grows into the tail: 5e-13 relative at
        # 3 sigma, 1.5e-12 at 5 (6e-12 at 8) on macOS, and it varies between platforms.
        variance_tolerance = 1e-11 if a < 3.5 else 1e-10
    else:
        # Here truncnorm's variance is off by 4e-10 (12 sigma) to 2.6e-8 (37 sigma)
        # and differs between platforms by 2.4e-7, so the reference is quadrature.
        # Measured against it: 6e-16 relative at most from 3 sigma up.
        standard_mean, standard_variance = _tail_moments(a)
        ref_mean, ref_variance = mean + sigma * standard_mean, sigma * sigma * standard_variance
        variance_tolerance = 1e-12
    assert expected == pytest.approx(ref_mean, rel=1e-12, abs=1e-12 * sigma)
    # abs=0: the default 1e-12 would hide relative errors in the small variances.
    assert variance == pytest.approx(ref_variance, rel=variance_tolerance, abs=0.0)
    assert expected >= lower and expected >= mean


def test_truncated_moments_far_limits() -> None:
    # A limit so far above the mean that the tail probability underflows:
    # the variable sits just above the limit, by sigma / a.
    expected, variance = truncated_gaussian_moments(0.0, 1.0, 60.0)
    assert expected - 60.0 == pytest.approx(1.0 / 60.0, rel=1e-3)
    assert variance == pytest.approx(1.0 / 60.0**2, rel=2e-3)
    # A limit far below the mean changes nothing, exactly.
    assert truncated_gaussian_moments(1.0, 0.01, 1.0 - (EXACT_SIGMAS + 0.1) * 0.1) == (1.0, 0.01)
    # No spread: the value itself, or the limit.
    assert truncated_gaussian_moments(0.2, 0.0, 0.0) == (0.2, 0.0)
    assert truncated_gaussian_moments(-0.2, 0.0, 0.0) == (0.0, 0.0)


def test_non_detection_moments_bound_a_surprising_silence() -> None:
    sigma = 0.05
    # Up to SURPRISE_SIGMAS: the truncated normal moments.
    for a in (-2.0, 0.0, 1.5, SURPRISE_SIGMAS):
        assert non_detection_moments(-a * sigma, sigma**2, 0.0) == pytest.approx(
            truncated_gaussian_moments(-a * sigma, sigma**2, 0.0), rel=1e-15
        )
    # Beyond: those of a prediction widened to put the limit SURPRISE_SIGMAS away.
    mean = -0.6
    wide = -mean / SURPRISE_SIGMAS
    ref_mean, ref_variance = truncnorm.stats(SURPRISE_SIGMAS, inf, loc=mean, scale=wide, moments="mv")
    expected, variance = non_detection_moments(mean, sigma**2, 0.0)
    assert expected == pytest.approx(float(ref_mean), rel=1e-11)
    assert variance == pytest.approx(float(ref_variance), rel=1e-10)
    assert variance > sigma**2 and 0.0 < expected < 0.5 * wide
    # Continuous across the bound.
    below = non_detection_moments(-(SURPRISE_SIGMAS - 1e-9) * sigma, sigma**2, 0.0)
    above = non_detection_moments(-(SURPRISE_SIGMAS + 1e-9) * sigma, sigma**2, 0.0)
    assert above == pytest.approx(below, rel=1e-7)
    # Nothing to use.
    assert non_detection_moments(0.5, sigma**2, 0.0) == (0.5, sigma**2)
    assert non_detection_moments(-0.5, 0.0, 0.0) == (-0.5, 0.0)


def _plane_angle(d, fov):
    d = d / np.linalg.norm(d)
    outward = np.array(
        [
            [np.cos(fov[0]), 0.0, -np.sin(fov[0])],
            [-np.cos(fov[0]), 0.0, -np.sin(fov[0])],
            [0.0, np.cos(fov[1]), -np.sin(fov[1])],
            [0.0, -np.cos(fov[1]), -np.sin(fov[1])],
        ]
    )
    return np.arcsin((outward @ d).max())


@pytest.mark.parametrize("fov", [(HALF, HALF), (HALF, pi / 6), (0.2, 1.5)])
def test_outside_angle_is_positive_exactly_when_the_sensor_is_silent(fov) -> None:
    rng = np.random.default_rng(4)
    config = _config(fov=fov)
    seen = 0
    for direction in rng.normal(size=(3000, 3)):
        angle = outside_fov_angle(IDENTITY, 0, config, _references(7.0e6 * direction))
        in_view = (
            abs(np.arctan2(direction[0], direction[2])) <= fov[0]
            and abs(np.arctan2(direction[1], direction[2])) <= fov[1]
        )
        assert (angle <= 0.0) == in_view
        assert angle == pytest.approx(_plane_angle(direction, fov), abs=1e-12)
        seen += in_view
    assert 30 < seen < 2000


def test_outside_angle_follows_the_mount_the_attitude_and_the_sensor_kind() -> None:
    # Sensor z along body +x; attitude turns inertial +y onto body +x.
    config = _config(kind=4)
    config[1][0] = [np.cos(pi / 4), 0.0, -np.sin(pi / 4), 0.0]
    q = np.array([np.cos(pi / 4), 0.0, 0.0, -np.sin(pi / 4)])
    references = np.array([np.zeros(3), [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]])
    assert outside_fov_angle(q, 0, config, references) == pytest.approx(-HALF, abs=1e-12)
    # The Earth sensor reads row 2, which is 90 degrees off its axis.
    earth = _config(kind=5)
    earth[1][0] = config[1][0]
    assert outside_fov_angle(q, 0, earth, references) == pytest.approx(pi / 2 - HALF, abs=1e-12)


def test_non_detection_valid() -> None:
    target = np.array([0.0, 0.0, 1.0])
    assert non_detection_valid(0, _config(5), _references(target), False)
    assert non_detection_valid(0, _config(4), _references(target), True)
    assert not non_detection_valid(0, _config(4), _references(target), False)
    assert not non_detection_valid(0, _config(5, enabled=False), _references(target), True)
    assert not non_detection_valid(0, _config(5), _references(np.zeros(3)), True)
    assert not non_detection_valid(0, _config(5), _references(np.array([np.nan, 0.0, 1.0])), True)
    for fov in ((HALF, pi / 2), (pi / 2, HALF), (0.0, HALF), (HALF, 2.0)):
        assert not non_detection_valid(0, _config(5, fov=fov), _references(target), True)
    for kind in (0, 1, 2, 3):
        config = _config(5)
        config[0][0] = kind
        assert not non_detection_valid(0, config, _references(target), True)


def test_sigma_terms_are_the_normalised_change_of_mean_and_variance() -> None:
    # Sigma points that put the target at given angles from one side.
    theta = HALF + np.array([-0.03, 0.02, -0.08, -0.05, 0.01])
    q_pts = np.array([[np.cos(t / 2), 0.0, np.sin(t / 2), 0.0] for t in theta])
    w_m = np.array([0.2, 0.2, 0.2, 0.2, 0.2])
    w_c = np.array([0.4, 0.15, 0.15, 0.15, 0.15])
    references = _references(np.array([0.0, 0.0, 1.0]))
    dz, shift, spread = non_detection_sigma_terms(q_pts, w_m, w_c, 0, _config(), references, True)
    angle = theta - HALF
    mean = w_m @ angle
    variance = w_c @ (angle - mean) ** 2
    ref_mean, ref_variance = truncnorm.stats(
        -mean / np.sqrt(variance), inf, loc=mean, scale=np.sqrt(variance), moments="mv"
    )
    np.testing.assert_allclose(dz, angle - mean, atol=1e-13)
    assert shift == pytest.approx((float(ref_mean) - mean) / variance, rel=1e-10)
    assert spread == pytest.approx((float(ref_variance) - variance) / variance**2, rel=1e-9)
    assert shift > 0.0 and spread < 0.0
    # Nothing to use: both terms are exactly zero.
    for config, lit in ((_config(4), False), (_config(5, enabled=False), True)):
        assert non_detection_sigma_terms(q_pts, w_m, w_c, 0, config, references, lit)[1:] == (0.0, 0.0)


@pytest.mark.parametrize("cls", [AttitudeSequentialUKF, AttitudeSequentialSRUKF])
def test_mode_table_keeps_the_two_fine_sensor_options_independent(cls) -> None:
    table = EstimatorTable()
    args = (IDENTITY, np.zeros(3), np.eye(6) * 1e-4, 1e-10)
    underweight = table.register(cls(*args, alpha=0.5, fine_sensor_underweighting=True))
    missing = table.register(
        cls(*args, kappa=1.0, fine_sensor_underweighting=False, fine_sensor_no_reading_update=True)
    )

    rows = table.to_runtime().ukf_params
    np.testing.assert_array_equal(rows[0], [1.0, 2.0, 0.0, 0.0, 0.0])
    np.testing.assert_array_equal(rows[underweight], [0.5, 2.0, 0.0, 1.0, 0.0])
    np.testing.assert_array_equal(rows[missing], [1.0, 2.0, 1.0, 0.0, 1.0])


@pytest.mark.parametrize("cls", [AttitudeSequentialUKF, AttitudeSequentialSRUKF])
def test_estimator_switch_is_off_by_default_and_reaches_the_compiled_update(cls) -> None:
    covariance = np.diag([0.05**2] * 3 + [1e-8] * 3)
    theta = HALF - 0.05
    q = np.array([np.cos(theta / 2), 0.0, np.sin(theta / 2), 0.0])
    # Underweighting (on by default) is switched off to isolate this switch.
    plain = cls(q, np.zeros(3), covariance, 1e-10, fine_sensor_underweighting=False)
    switched = cls(
        q, np.zeros(3), covariance, 1e-10,
        fine_sensor_underweighting=False, fine_sensor_no_reading_update=True,
    )
    assert plain.fine_sensor_no_reading_update is False
    assert switched.fine_sensor_no_reading_update is True
    # Fourth element: fine_sensor_underweighting (#306); fifth: this switch.
    np.testing.assert_array_equal(prepare_ukf_params(plain), [1.0, 2.0, 0.0, 0.0, 0.0])
    np.testing.assert_array_equal(prepare_ukf_params(switched), [1.0, 2.0, 0.0, 0.0, 1.0])
    np.testing.assert_array_equal(switched.ukf_params, [1.0, 2.0, 0.0])

    kind = 3 if cls is AttitudeSequentialUKF else 4
    target = np.array([0.0, 0.0, 1.0])

    def run(estimator, sensor, references, **params):
        state = [x.copy() for x in estimator.prepare()]
        params.setdefault("ukf_params", prepare_ukf_params(estimator))
        update_estimator(
            kind, state[0], state[1], state[2], state[3], 0.0, np.full(2, np.nan),
            _config(sensor), references=references, **params,
        )
        return state[0], state[2]

    def same(a, b):
        return np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1])

    off = run(plain, 5, _references(target))
    on = run(switched, 5, _references(target))
    assert not same(on, off)
    # The estimate has turned further about y, past the edge of the field of view.
    assert 2.0 * np.arctan2(on[0][2], on[0][0]) > HALF
    # No switch in the parameters (three or four elements, or none): off.
    assert same(run(switched, 5, _references(target), ukf_params=np.array([1.0, 2.0, 0.0])), off)
    assert same(
        run(switched, 5, _references(target), ukf_params=np.array([1.0, 2.0, 0.0, 0.0])), off
    )
    assert same(run(switched, 5, _references(target), ukf_params=None), off)
    # The Sun sensor also needs a lit Sun in row 3 of the references.
    assert not same(run(switched, 4, _references(target, 1.0)), off)
    assert not same(run(switched, 4, _references(target, 0.3)), off)
    assert same(run(switched, 4, _references(target, 0.0)), off)
    assert same(run(switched, 4, _references(target)[:3]), off)
    # The Earth sensor does not.
    assert same(run(switched, 5, _references(target)[:3]), on)


def test_batched_filter_has_no_switch() -> None:
    covariance = np.diag([0.05**2] * 3 + [1e-8] * 3)
    with pytest.raises(TypeError):
        AttitudeBatchedUKF(IDENTITY, np.zeros(3), covariance, 1e-10, fine_sensor_no_reading_update=True)
    estimator = AttitudeBatchedUKF(IDENTITY, np.zeros(3), covariance, 1e-10)
    np.testing.assert_array_equal(prepare_ukf_params(estimator), [1.0, 2.0, 0.0])
