"""Independent check of the clipped coarse Sun sensor update in the attitude filters.

The coarse Sun sensor reads ``clip(k * max(0, n . s) + bias + noise, 0, saturation)``.
A reading at a limit says only that the Sun is at or beyond it, so the filters
use the moments of the clipped reading (a Tobit-style update) instead of
treating the reading as a point on the cosine law.

References, all written in numpy in ``css_censored_update_reference.py`` next to
this file and independent of the GenADCS estimator code:

* truth attitudes drawn from the prior and readings from the sensor model above;
* the posterior for each reading by importance sampling of the prior with the
  exact likelihood (a density for a reading between the limits, a tail
  probability for a reading at a limit);
* the textbook Kalman update for a reading far from both limits.

Conventions: scalar-first quaternion ``q_body<-inertial``, left error
``q_true = Exp(e) * q_hat``, kinematics ``q(t + dt) = Exp(-w dt) * q(t)``.
"""

from __future__ import annotations

import numpy as np
import pytest

from GenADCS.tests.conformance.hardware.ADCS_subsystem.estimators.css_censored_update_reference import (
    BACKENDS,
    EDGE_CASES,
    FACES,
    FILTERS,
    LINEAR_CASES,
    LINEAR_NOISE,
    LINEAR_SIGMA,
    LOOP_CSS_STD,
    LOOP_GYRO_STD,
    NOISE_STD,
    WIDE_PRIOR_ALLOWED,
    _package_step,
    _prior,
    _qexp,
    _qinv,
    _qlog,
    _qmul,
    best_linear_update,
    closed_loop_nees,
    edge_statistics,
    linear_update,
    wide_prior_failures,
)


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("case", list(LINEAR_CASES))
@pytest.mark.parametrize("kind", FILTERS)
@pytest.mark.parametrize("backend", BACKENDS)
def test_clipped_reading_gives_the_best_linear_update(backend: str, kind: str, case: str) -> None:
    """The estimate is 0.5 sigma from a limit and the reading is on the other side of it.

    With a 0.005 rad prior the cosine is linear in the attitude error, so the
    best linear update follows from the mean, variance and covariance of the
    reading, which are integrated from the sensor model. Before this
    change the EKF and MEKF did not move at all with the estimate in the dark
    or in saturation, and the UKFs moved 18 to 36 % too little.
    """
    incidence, reading, saturation = LINEAR_CASES[case]
    step = _package_step(backend, kind, noise_std=LINEAR_NOISE, saturation=saturation)
    shift, covariance = linear_update(step, incidence, reading)
    shift_ref, variance_ref = best_linear_update(incidence, reading, saturation)
    # The unscented filters also see the cosine's curvature: 0.8 % at 26 deg incidence.
    assert shift[0] == pytest.approx(shift_ref, rel=0.015)
    assert LINEAR_SIGMA**2 - covariance[0, 0] == pytest.approx(
        LINEAR_SIGMA**2 - variance_ref, rel=0.015
    )
    # Only the rotation about x is observed. The covariance reset after the
    # correction changes the other two variances at second order (1e-5).
    assert max(abs(shift[1]), abs(shift[2])) < 1e-6 * abs(shift_ref)
    np.testing.assert_allclose(
        covariance[1:, 1:], np.eye(2) * LINEAR_SIGMA**2, rtol=1e-3, atol=1e-9 * LINEAR_SIGMA**2
    )


@pytest.mark.parametrize("kind", FILTERS)
@pytest.mark.parametrize("backend", BACKENDS)
def test_reading_far_from_the_limits_gives_the_textbook_update(backend: str, kind: str) -> None:
    """Cosine 0.5, more than 100 standard deviations inside both limits: the
    Kalman update with H = -sin(incidence) and R = noise^2. Unchanged by the
    clipped-reading step."""
    incidence, reading = np.pi / 3.0, 0.5025
    step = _package_step(backend, kind, noise_std=LINEAR_NOISE)
    shift, covariance = linear_update(step, incidence, reading)
    slope = -np.sin(incidence)
    variance = slope**2 * LINEAR_SIGMA**2 + LINEAR_NOISE**2
    gain = slope * LINEAR_SIGMA**2 / variance
    # The unscented filters also see the cosine's curvature over the sigma spread (0.5 %).
    tolerance = 1e-5 if kind in ("mekf", "ekf") else 1e-2
    assert shift[0] == pytest.approx(gain * (reading - 0.5), rel=tolerance)
    assert LINEAR_SIGMA**2 - covariance[0, 0] == pytest.approx(gain**2 * variance, rel=tolerance)


@pytest.mark.parametrize("kind", FILTERS)
@pytest.mark.parametrize("backend", BACKENDS)
def test_information_fades_smoothly_into_the_dark(backend: str, kind: str) -> None:
    """A reading of 0.01 with the estimate from 4 sigma lit to 9 sigma dark.

    The variance removed by the update falls steadily with the probability
    that the sensor is lit: all of the textbook amount when surely lit, none
    when surely dark, and no step in between.
    """
    step = _package_step(backend, kind, noise_std=LINEAR_NOISE)
    removed = []
    for sigmas in (4.0, 2.0, 1.0, 0.0, -1.0, -2.0, -4.0, -9.0):
        incidence = 0.5 * np.pi - sigmas * LINEAR_SIGMA
        _, covariance = linear_update(step, incidence, 0.01)
        removed.append(LINEAR_SIGMA**2 - covariance[0, 0])
    textbook = LINEAR_SIGMA**4 / (LINEAR_SIGMA**2 + LINEAR_NOISE**2)
    assert removed[0] == pytest.approx(textbook, rel=2e-3)
    assert np.all(np.diff(removed) < 0.0), removed
    assert np.all(np.abs(np.diff(removed)) < 0.5 * textbook), removed
    assert abs(removed[-1]) < 1e-6 * textbook


@pytest.mark.parametrize("kind", FILTERS)
@pytest.mark.parametrize("backend", BACKENDS)
def test_one_update_across_the_edge_against_the_sampled_posterior(backend: str, kind: str) -> None:
    """Estimate 0.1 and 0.3 rad on each side of the edge, prior 0.05 to 0.5 rad.

    300 truth draws per case. The update must be consistent (mean attitude
    NEES near 3) and nearly as accurate as the mean of the sampled posterior,
    which is the best any estimator can do. Before this change the EKF and
    MEKF reached a NEES of 1200 (0.1 rad lit, prior 0.5 rad) and ignored every
    reading with the estimate in the dark; the UKFs were up to 2.8 % worse
    than the sampled posterior mean.
    """
    step = _package_step(backend, kind, noise_std=NOISE_STD)
    for margin, sigma in EDGE_CASES:
        nees, rms, sampled_rms = edge_statistics(step, margin, sigma)
        label = f"margin {margin} rad, prior {sigma} rad"
        # Mean of 300 chi-square(3) draws: 3 +/- 0.14. The EKF linearisation
        # at a 0.5 rad prior adds up to 1.1.
        assert 2.4 < nees < 4.6, f"{label}: mean attitude NEES {nees}"
        assert rms < 1.02 * sampled_rms, f"{label}: RMS {rms} rad, sampled posterior {sampled_rms}"


@pytest.mark.parametrize("kind", FILTERS)
@pytest.mark.parametrize("backend", BACKENDS)
def test_closed_loop_is_consistent_across_the_terminator(backend: str, kind: str) -> None:
    """25 seeds, 200 ticks, side faces crossing the day/night edge every revolution.

    Before this change the mean attitude NEES was 11.5 to 12 for the EKF and
    MEKF and 33 for the batched UKF (3.8 for the sequential UKF and SRUKF).
    """
    step = _package_step(
        backend, kind, normals=FACES, noise_std=LOOP_CSS_STD, gyro_std=LOOP_GYRO_STD
    )
    nees, across_rms = closed_loop_nees(step)
    assert 2.4 < nees < 4.5, f"mean attitude NEES {nees}"
    assert across_rms < 1e-3, f"RMS error across the Sun line {across_rms} rad"


@pytest.mark.parametrize("kind", FILTERS)
@pytest.mark.parametrize("backend", BACKENDS)
def test_unlikely_valid_reading_is_not_overshot(backend: str, kind: str) -> None:
    """Estimate 1 sigma in the dark (prior 0.05 rad), reading 0.3.

    The reading is far above the dark level, so it is the cosine plus noise,
    and the estimate should move by the Kalman step on the unclipped cosine:
    0.347 rad (0.355 rad explains the reading exactly). The best linear update
    over all readings alone moves it 0.63 to 0.66 rad; 3e7c3c25 does not move
    at all (EKF, MEKF) or moves 0.44 rad (UKFs).
    """
    sigma, noise_std, reading = 0.05, 5e-3, 0.3
    incidence = 0.5 * np.pi + sigma
    step = _package_step(backend, kind, noise_std=noise_std)
    q_hat = _qexp(np.array([incidence, 0.0, 0.0]))
    q1, _, p1 = step(q_hat, np.zeros(3), _prior(sigma), np.zeros((3, 3)), 0.0, reading)
    shift = _qlog(_qmul(q1, _qinv(q_hat)))
    slope = -np.sin(incidence)
    gain = slope * sigma**2 / (slope**2 * sigma**2 + noise_std**2)
    # The unscented filters see the cosine's curvature over the sigma spread.
    assert shift[0] == pytest.approx(gain * (reading - np.cos(incidence)), rel=0.03)
    assert abs(shift[0]) < sigma + np.arcsin(reading)
    assert max(abs(shift[1]), abs(shift[2])) < 1e-6
    # The reading is not treated as more informative than a lit one.
    assert p1[0, 0] > sigma**2 * noise_std**2 / (slope**2 * sigma**2 + noise_std**2)


@pytest.mark.parametrize("prior", [1.0, 1.5])
@pytest.mark.parametrize("kind", FILTERS)
@pytest.mark.parametrize("backend", BACKENDS)
def test_wide_prior_keeps_the_covariance_finite(backend: str, kind: str, prior: float) -> None:
    """Acquisition from a 1.0 and a 1.5 rad prior, 12 seeds, 100 ticks.

    With so wide a prior the cosine's spread exceeds its range and the
    linearised update is crude on any filter, but it must not diverge. The
    best linear update alone made the MEKF covariance explode here (prior
    1.5 rad: every seed, within a few ticks), which is why the step is bounded.
    No filter may fail more often than it does on 3e7c3c25.
    """
    step = _package_step(
        backend, kind, normals=FACES, noise_std=5e-3, gyro_std=LOOP_GYRO_STD, saturation=1.0
    )
    assert wide_prior_failures(step, prior) <= WIDE_PRIOR_ALLOWED[kind]
