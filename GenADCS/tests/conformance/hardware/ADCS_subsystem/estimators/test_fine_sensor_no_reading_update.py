"""Independent check of the no-reading update for the fine Sun and fine Earth sensors.

A fine sensor returns no reading while its target is outside the field of view
(FOV): both angles ``atan2(x, z)`` and ``atan2(y, z)`` of the target in the
sensor frame must be within the two half-angles. With
``fine_sensor_no_reading_update`` the sequential UKF and SRUKF use that silence
as "the target is outside the FOV" (a negative-information, or non-detection,
update).

References, all written in numpy/scipy (the first three in
``fine_sensor_no_reading_reference.py`` next to this file) and independent of
the GenADCS estimator code:

* the sensor rule above for truth, readings and the in-view test;
* the angle to the nearest of the four planes that bound the FOV;
* a separate sigma-point implementation of the update, with the truncated
  normal moments from ``scipy.stats.truncnorm``;
* the posterior of the attitude error given "no reading", by sampling the
  prior and keeping the draws whose target is out of view.

Conventions: scalar-first quaternion ``q_body<-inertial``, left error
``q_true = Exp(e) * q_hat``, kinematics ``q(t + dt) = Exp(-w dt) * q(t)``.

What the update does and does not do (36 seeds, 900 ticks, Python backend,
gyro + fine Sun + fine Earth with 60 degree half-angles, a confident estimate
0.05 rad that is 70 to 180 degrees wrong, body tumbling at 0.3 to 1 deg/s):

* it moves the estimate until it no longer predicts the target in view; it
  does not find the true attitude;
* without a magnetometer 8 of 36 runs recover with it and 8 without it;
* with a magnetometer 32 of 36 recover with it and 35 without it: it does not
  help a lost filter, and can delay recovery, because the filter then ignores
  later readings that its estimate has out of view.

The tests below therefore check what can be observed: the one-update moments,
the gating, and that normal operation is not harmed.
"""

from __future__ import annotations

from functools import lru_cache
from math import sqrt

import numpy as np
import pytest

from GenADCS.tests.conformance.hardware.ADCS_subsystem.estimators.fine_sensor_no_reading_reference import (
    BACKENDS,
    EARTH_MOUNT,
    FIELD_NOISE,
    FILTERS,
    FINE_NOISE,
    GYRO_NOISE,
    HALF,
    ONE_SUN,
    ORBIT_RATE,
    SUN,
    Step,
    _qexp,
    _qinv,
    _qlog,
    _qmul,
    _rotate,
    _rotm,
    attitude_with_target,
    in_view,
    outside_angle,
    package_step,
    prior,
    reference_update,
    sensor_set,
    silent_update,
)


# ---------------------------------------------------------------------------
# One update against the separate numpy implementation
# ---------------------------------------------------------------------------

# (prior sigma in rad, angle inside the FOV edge in sigmas, azimuth in rad).
# 12 sigma inside exercises the bound on a surprising silence.
REFERENCE_CASES = (
    (0.05, 2.0, 0.0), (0.05, 1.0, 0.4), (0.05, 0.0, 0.0), (0.05, -1.0, 0.0),
    (0.2, 2.0, 0.0), (0.2, 1.0, np.pi / 4), (0.2, 0.0, 0.4), (0.2, -1.0, 0.0),
    (0.05, 12.0, 0.4), (0.05, 3.5, 0.0),
)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("kind", FILTERS)
@pytest.mark.parametrize("sigma, inside, azimuth", REFERENCE_CASES)
def test_one_update_matches_the_separate_numpy_implementation(
    backend: str, kind: str, sigma: float, inside: float, azimuth: float
) -> None:
    q = attitude_with_target(HALF - inside * sigma, azimuth)
    expected_q, expected_p = reference_update(q, prior(sigma), SUN)
    q1, w1, p1 = silent_update(package_step(backend, kind), q, sigma)
    shift = _qlog(_qmul(expected_q, _qinv(q)))
    assert np.linalg.norm(shift) > 1e-3 * sigma  # the case does something
    np.testing.assert_allclose(_qlog(_qmul(q1, _qinv(expected_q))), 0.0, atol=1e-9 * sigma)
    np.testing.assert_allclose(p1, expected_p, rtol=0.0, atol=2e-9 * sigma**2)
    np.testing.assert_allclose(w1, 0.0, atol=1e-12)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("kind", FILTERS)
def test_surprising_silence_moves_the_target_out_of_view_and_widens_the_covariance(
    backend: str, kind: str
) -> None:
    """Target 10 degrees off the axis of a 60 degree sensor, prior 0.05 rad.

    The edge is 50 degrees (17 sigma) away. The estimate must move by about
    that angle, not by a multiple of it, and must not become more certain
    than it was: its prediction has just been contradicted. The spread along
    the move is widened to a third of the 50 degrees and becomes 0.077 rad
    after truncation, against 0.05 rad before.
    """
    sigma = 0.05
    q = attitude_with_target(np.deg2rad(10.0))
    q1, _, p1 = silent_update(package_step(backend, kind), q, sigma)
    moved = np.linalg.norm(_qlog(_qmul(q1, _qinv(q))))
    after = outside_angle(_rotm(q1) @ SUN)[0]
    assert 0.0 < after < np.deg2rad(15.0)
    assert np.deg2rad(50.0) < moved < np.deg2rad(65.0)
    assert 2.0 * sigma**2 < np.linalg.eigvalsh(p1[:3, :3]).max() < 3.0 * sigma**2
    assert np.linalg.eigvalsh(p1).min() > 0.0


# ---------------------------------------------------------------------------
# One update against the sampled posterior
# ---------------------------------------------------------------------------


@lru_cache(maxsize=None)
def _sampled(sigma: float, off_boresight: float, azimuth: float, draws: int = 600_000):
    """Prior draws of the attitude error whose target is out of view."""
    rng = np.random.default_rng(int(1e4 * sigma) + int(1e3 * off_boresight) + int(10 * azimuth))
    errors = rng.normal(size=(draws, 3)) * sigma
    target = _rotm(attitude_with_target(off_boresight, azimuth)) @ SUN
    kept = errors[~in_view(_rotate(errors, target))]
    assert len(kept) > 2000
    return kept


def posterior_statistics(step: Step, sigma: float, off_boresight: float, azimuth: float):
    """NEES and RMS error of the update over the sampled posterior.

    Returns ``(nees, nees without the update, rms error, rms error of the
    posterior mean, rms error without the update)`` for the three attitude axes.
    """
    q = attitude_with_target(off_boresight, azimuth)
    errors = _sampled(sigma, off_boresight, azimuth)
    q1, _, p1 = silent_update(step, q, sigma)
    residual = errors - _qlog(_qmul(q1, _qinv(q)))
    nees = np.einsum("ni,ij,nj->n", residual, np.linalg.inv(p1[:3, :3]), residual).mean()
    nees_prior = (errors**2).sum(axis=1).mean() / sigma**2
    return (
        float(nees),
        float(nees_prior),
        float(np.sqrt((residual**2).sum(axis=1).mean())),
        float(np.sqrt(np.trace(np.cov(errors.T)))),
        float(np.sqrt((errors**2).sum(axis=1).mean())),
    )


@pytest.mark.parametrize("kind", FILTERS)
@pytest.mark.parametrize("sigma", (0.05, 0.1, 0.2))
@pytest.mark.parametrize("inside", (2.0, 1.0, 0.0, -1.0))
def test_update_is_consistent_with_the_sampled_posterior_along_a_side(
    kind: str, sigma: float, inside: float
) -> None:
    """Estimate ``inside`` sigmas inside the edge (negative: outside), away from a corner.

    Without the update the error over the draws that are really out of view
    has a NEES of up to 7.8 (3 is consistent). With it the NEES is 3 and the
    error is that of the posterior mean.
    """
    nees, nees_prior, rms, rms_best, rms_prior = posterior_statistics(
        package_step("python", kind), sigma, HALF - inside * sigma, 0.0
    )
    assert 2.8 < nees < 3.25
    assert rms < 1.01 * rms_best
    if inside >= 1.0:
        assert nees_prior > 4.3 and rms < 0.75 * rms_prior


@pytest.mark.parametrize("kind", FILTERS)
@pytest.mark.parametrize("sigma", (0.05, 0.1, 0.2))
def test_update_towards_a_corner_is_cruder_but_still_better_than_none(
    kind: str, sigma: float
) -> None:
    """Target heading for a corner of the FOV, 1.5 sigma inside it.

    Two sides are in reach, so the angle to the nearest side is far from
    Gaussian. Measured NEES about 3.4, against 5 to 6 without the update.
    """
    corner = np.arctan(np.tan(HALF) * sqrt(2.0))  # off-boresight angle of the corner
    assert abs(outside_angle(_rotm(attitude_with_target(corner, np.pi / 4)) @ SUN)[0]) < 1e-12
    nees, nees_prior, rms, rms_best, rms_prior = posterior_statistics(
        package_step("python", kind), sigma, corner - 1.5 * sigma, np.pi / 4
    )
    assert nees < 4.2 and nees < 0.8 * nees_prior
    assert rms < 1.05 * rms_best and rms < 0.9 * rms_prior


@pytest.mark.parametrize("kind", FILTERS)
@pytest.mark.parametrize("inside", (2.0, 1.0, 0.0, -1.0))
def test_update_from_a_wide_prior_is_weak_but_does_no_harm(kind: str, inside: float) -> None:
    """Prior 0.5 rad: the sigma points span the whole FOV and the Gaussian fit is crude.

    The correction is 2 to 7 times too small when the estimate is inside the
    FOV, and the covariance stays too small (NEES 4 to 7.7, as without the
    update). The error is never larger than without the update.
    """
    sigma = 0.5
    nees, nees_prior, rms, _, rms_prior = posterior_statistics(
        package_step("python", kind), sigma, HALF - inside * sigma, 0.0
    )
    assert rms <= 1.0005 * rms_prior
    # Measured at the edge of the field of view: 3.21, against 3.16 without the
    # update (3 is nominal for the three attitude states).
    assert nees <= max(1.01 * nees_prior, 3.25)


# ---------------------------------------------------------------------------
# Gating: when the silence must not be used
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("kind", FILTERS)
def test_silence_is_ignored_unless_it_can_only_mean_out_of_view(backend: str, kind: str) -> None:
    sigma = 0.05
    q = attitude_with_target(HALF - sigma)

    def same(a, b):
        return all(np.array_equal(x, y) for x, y in zip(a, b))

    earth = package_step(backend, kind)
    off = silent_update(earth, q, sigma, on=False)
    assert not same(silent_update(earth, q, sigma), off)
    # The Earth sensor does not depend on the Sun being lit.
    assert same(silent_update(earth, q, sigma, sun_lit=False), silent_update(earth, q, sigma))

    sun = package_step(backend, kind, ONE_SUN)
    sun_off = silent_update(sun, q, sigma, sun=True, on=False)
    assert not same(silent_update(sun, q, sigma, sun=True), sun_off)
    # Eclipse: the Sun sensor is silent whatever the attitude.
    assert same(silent_update(sun, q, sigma, sun=True, sun_lit=False), sun_off)

    # A disabled sensor is silent whatever the attitude.
    disabled = package_step(backend, kind, enabled=[False])
    assert same(silent_update(disabled, q, sigma), silent_update(disabled, q, sigma, on=False))

    # A half-angle of 90 degrees or more is not a pyramid in front of the sensor.
    wide = package_step(backend, kind, fov=(HALF, 0.5 * np.pi))
    assert same(silent_update(wide, q, sigma), silent_update(wide, q, sigma, on=False))

    # No target direction (for example no ephemeris).
    blank = np.zeros((3, 3))
    args = (q, np.zeros(3), prior(sigma), 0.0, np.full(2, np.nan), blank)
    assert same(earth(*args), earth(*args, on=False))

    # The filter already has the target well out of view: nothing to learn.
    out = attitude_with_target(HALF + 10.0 * sigma)
    assert same(silent_update(earth, out, sigma), silent_update(earth, out, sigma, on=False))

    # A reading that is only partly NaN is not "no reading".
    partly = (q, np.zeros(3), prior(sigma), 0.0, np.array([0.1, np.nan]),
              np.array([np.zeros(3), np.zeros(3), SUN]))
    assert same(earth(*partly), earth(*partly, on=False))


# ---------------------------------------------------------------------------
# Closed loop: no harm in normal operation, and what happens to a lost filter
# ---------------------------------------------------------------------------


def _nadir(t: float) -> np.ndarray:
    return np.array([np.cos(ORBIT_RATE * t), np.sin(ORBIT_RATE * t), 0.0])


def _field(t: float) -> np.ndarray:
    a = 2.0 * ORBIT_RATE * t
    return 3e-5 * np.array([0.6 * np.cos(a), 0.5, 0.8 * np.sin(a)])


def _fine_reading(q_true, mount, target, rng, lit=True) -> np.ndarray:
    s = _rotm(mount) @ _rotm(q_true) @ target
    noise = FINE_NOISE * rng.normal(size=2)
    if not lit or not in_view(s)[0]:
        return np.full(2, np.nan)
    return np.array([np.arctan2(s[0], s[2]), np.arctan2(s[1], s[2])]) + noise


def closed_loop(
    step: Step,
    sensors: tuple,
    q_true: np.ndarray,
    q_hat: np.ndarray,
    rate: np.ndarray,
    sigma: float,
    on: bool,
    seed: int,
    ticks: int,
    lit=lambda t: True,
):
    """Constant body rate, readings from the numpy sensor models, 1 s ticks.

    Returns the attitude error angle and the three-axis NEES per tick, the
    number of sensor ticks without a fine reading, and the final estimate.
    """
    rng = np.random.default_rng(seed)
    w_hat = rate.copy()
    covariance = np.diag([sigma**2] * 3 + [1e-6] * 3)
    error = np.empty(ticks)
    nees = np.empty(ticks)
    silent = 0
    for k in range(ticks):
        t = float(k + 1)
        q_true = _qmul(_qexp(-rate), q_true)
        readings = []
        for kind, mount, _ in sensors:
            if kind == 0:
                readings.append(rate + GYRO_NOISE * rng.normal(size=3))
            elif kind == 1:
                readings.append(_rotm(q_true) @ _field(t) + FIELD_NOISE * rng.normal(size=3))
            elif kind == 4:
                readings.append(_fine_reading(q_true, mount, SUN, rng, lit(t)))
            else:
                readings.append(_fine_reading(q_true, mount, _nadir(t), rng))
            silent += int(kind in (4, 5) and np.isnan(readings[-1][0]))
        # Fine readings come first in the estimator's reading vector only if
        # the sensor list has them first: order by kind code, as the config does.
        order = np.argsort([s[0] for s in sensors], kind="stable")
        z = np.concatenate([readings[i] for i in order])
        references = np.array([_field(t), SUN * 1.5e11, _nadir(t) * 7e6])
        q_hat, w_hat, covariance = step(
            q_hat, w_hat, covariance, 1.0, z, references, on, bool(lit(t))
        )
        e = _qlog(_qmul(q_true, _qinv(q_hat)))
        error[k] = np.linalg.norm(e)
        nees[k] = e @ np.linalg.solve(covariance[:3, :3], e)
    return error, nees, silent, (q_hat, w_hat, covariance)


def _tracking_case(seed: int, rate_deg: float):
    rng = np.random.default_rng(5000 + seed)
    v = rng.normal(size=3)
    q_true = _qexp(v / np.linalg.norm(v) * np.deg2rad(rng.uniform(0.0, 15.0)))
    w = rng.normal(size=3)
    rate = w / np.linalg.norm(w) * np.deg2rad(rate_deg)
    return q_true, _qmul(_qexp(-0.05 * rng.normal(size=3)), q_true), rate


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("kind", FILTERS)
@pytest.mark.parametrize("magnetometer", (False, True))
def test_tracking_with_both_targets_in_view_is_bit_identical(
    backend: str, kind: str, magnetometer: bool
) -> None:
    sensors = sensor_set(magnetometer)
    step = package_step(backend, kind, sensors)
    q_true, q_hat, rate = _tracking_case(0, 0.0)
    runs = [closed_loop(step, sensors, q_true, q_hat, rate, 0.05, on, 0, 150) for on in (False, True)]
    assert runs[0][2] == 0
    assert all(np.array_equal(a, b) for a, b in zip(runs[0][3], runs[1][3]))
    assert np.array_equal(runs[0][0], runs[1][0])
    assert runs[1][0][-1] < np.deg2rad(0.2)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("kind", FILTERS)
def test_eclipse_pass_with_the_sun_in_view_is_bit_identical(backend: str, kind: str) -> None:
    """The Sun sensor is silent for ticks 30 to 119 because of the eclipse alone."""
    sensors = sensor_set(False)
    step = package_step(backend, kind, sensors)
    q_true, q_hat, rate = _tracking_case(1, 0.0)
    lit = lambda t: not 30 <= t < 120  # noqa: E731
    runs = [
        closed_loop(step, sensors, q_true, q_hat, rate, 0.05, on, 1, 150, lit) for on in (False, True)
    ]
    assert runs[1][2] == 90
    assert all(np.array_equal(a, b) for a, b in zip(runs[0][3], runs[1][3]))
    assert np.array_equal(runs[0][0], runs[1][0])


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("kind", FILTERS)
@pytest.mark.parametrize("magnetometer", (False, True))
def test_correctly_predicted_out_of_view_passes_are_essentially_unchanged(
    backend: str, kind: str, magnetometer: bool
) -> None:
    """Tumbling at 0.5 deg/s from a correct prior: targets leave and enter the view.

    The filter predicts each exit, so the silence carries almost no news.
    Python backend, 36 seeds, 600 ticks: RMS error 0.0990 deg without and
    0.0988 deg with the update, mean NEES 3.07 and 3.06.
    """
    sensors = sensor_set(magnetometer)
    step = package_step(backend, kind, sensors)
    rms = {False: [], True: []}
    nees = {False: [], True: []}
    silent = 0
    for seed in range(6):
        q_true, q_hat, rate = _tracking_case(seed, 0.5)
        for on in (False, True):
            error, run_nees, run_silent, _ = closed_loop(
                step, sensors, q_true, q_hat, rate, 0.05, on, seed, 400
            )
            rms[on].append(np.sqrt(np.mean(error[50:] ** 2)))
            nees[on].append(np.mean(run_nees[50:]))
            silent += run_silent * on
    assert silent > 1000  # the passes do happen
    assert np.mean(rms[True]) < 1.05 * np.mean(rms[False])
    assert np.mean(rms[True]) < np.deg2rad(0.5)
    assert abs(np.mean(nees[True]) - np.mean(nees[False])) < 0.3
    assert 2.0 < np.mean(nees[True]) < 4.5


def _lost_case(seed: int):
    """Estimate with both targets near the sensor axes; truth with both out of view."""
    rng = np.random.default_rng(1000 + seed)
    v = rng.normal(size=3)
    q_hat = _qexp(v / np.linalg.norm(v) * np.deg2rad(rng.uniform(5.0, 20.0)))
    while True:
        e = rng.normal(size=3)
        q_true = _qmul(_qexp(e / np.linalg.norm(e) * np.deg2rad(rng.uniform(70.0, 180.0))), q_hat)
        if not in_view(_rotm(q_true) @ SUN)[0] and not in_view(
            _rotm(EARTH_MOUNT) @ _rotm(q_true) @ _nadir(0.0)
        )[0]:
            return q_true, q_hat


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("kind", FILTERS)
def test_lost_filter_stops_predicting_targets_that_do_not_appear(backend: str, kind: str) -> None:
    """A confident, wrong estimate that expects both sensors to read. Body at rest.

    The true targets stay out of view, so no reading ever arrives. Without the
    update the estimate keeps both targets in view for ever. With it, after 30
    ticks neither is predicted in view by more than a degree. The estimate is
    consistent with the silence; it is not the true attitude, which the
    silence cannot give.
    """
    sensors = sensor_set(False)
    step = package_step(backend, kind, sensors)
    for seed in range(5):
        q_true, q_hat = _lost_case(seed)
        final = {}
        for on in (False, True):
            _, _, silent, final[on] = closed_loop(
                step, sensors, q_true, q_hat, np.zeros(3), 0.05, on, seed, 30
            )
            assert silent == 60
        for on in (False, True):
            q = final[on][0]
            sun = outside_angle(_rotm(q) @ SUN)[0]
            earth = outside_angle(_rotm(EARTH_MOUNT) @ _rotm(q) @ _nadir(30.0))[0]
            if on:
                assert sun > -np.deg2rad(1.0) and earth > -np.deg2rad(1.0)
            else:
                assert sun < -np.deg2rad(30.0) and earth < -np.deg2rad(30.0)
        covariance = final[True][2]
        assert np.all(np.isfinite(covariance)) and np.linalg.eigvalsh(covariance).min() > 0.0
