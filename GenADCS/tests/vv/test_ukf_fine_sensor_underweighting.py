"""Independent V&V of ``fine_sensor_underweighting`` in the sequential UKF and SRUKF.

With the switch on, a fine Sun/Earth sensor update adds to its noise covariance
``R`` the covariance of the angle curvature that the sigma points cannot see:
the cross terms ``sum_{i<j} M_a,ij M_b,ij`` of the Gaussian second-order term
``(1/2) tr(H_a P H_b P)``, with ``P = C C^T`` and ``M_a = C^T H_a C``. There is
no tuning parameter and the switch is off by default.

The oracle is the numpy filter in ``test_ukf_fov_gate.py`` (no GenADCS
estimator code), which computes the same term from its own Cholesky factor.
Truth and readings come from the numpy scenario there (20 fixed seeds).

How the cases are judged:

* gyro + fine Sun + fine Earth: the attitude is fully observable, so the total
  attitude error and the 6-state NEES are used;
* gyro + one fine sensor: the rotation about the line to the target is not
  observable, so only the observable part is used: the angle between the
  estimated and the true target direction in the body frame, and the NEES of
  that direction error in the plane perpendicular to the target (2 degrees of
  freedom).

What all six kernels give on these seeds, switch off -> on:

* targets 35 to 58 deg off boresight, 1 rad prior: the slowest run is below
  1 deg after 70 -> 30 ticks (it starts 169 deg off), the second slowest after
  43 -> 5; runs above the 99% NEES bound at tick 30: 3 -> 1;
* targets near boresight, 1 rad prior: slowest run 4 -> 5 ticks, median 3 -> 3;
  runs above the bound at tick 10: 1 -> 0;
* one fine Sun sensor, 1 rad prior: the Sun direction error is below 0.1 deg
  after at most 9 -> 14 ticks (median 8 -> 10) and ends the same (0.05 deg at
  most); no run is above the 2-dof bound at tick 10 or 60 either way;
* tracking from a 0.02 rad prior: the estimates differ by 2e-7 rad after 40
  ticks.

These 20 seeds are a regression set, not a measure of how often the switch
helps. On 200 other seeds (same counts on all six kernels), 1 rad prior and
targets 35 to 58 deg off boresight, switch off -> on: runs above the 99% NEES
bound at tick 60: 21 -> 7; runs that need more than 20 ticks to get below
1 deg: 17 -> 6; runs still above 1 deg after 150 ticks: 2 -> 1. Three runs
became more than 10 ticks slower. So the switch reduces the bad cases about
threefold but does not remove them.
"""

from __future__ import annotations

import numpy as np
import pytest

from .test_ukf_fov_gate import (
    BACKENDS,
    FILTERS,
    _angle,
    _package_step,
    _qinv,
    _qlog,
    _qmul,
    _reference_step,
    _rotm,
    _scenario,
)

CHI2_6_99 = 16.81  # 99% point of chi-square with 6 degrees of freedom
CHI2_2_99 = 9.21  # ... with 2 degrees of freedom
SEEDS = 20
GYRO_AND_SUN = slice(0, 5)


def _direction_error(q, p, q_true, direction):
    """Observable part with one direction sensor.

    Returns the angle (deg) between the estimated and the true target direction
    in the body frame, and the NEES of that direction error. To first order the
    true direction is ``b + e x b`` for the attitude error ``e``, so the error in
    the plane perpendicular to the estimated direction ``b`` has covariance
    ``N^T [b x] P_theta [b x]^T N`` with ``N`` a basis of that plane.
    """
    b = _rotm(q) @ direction
    b_true = _rotm(q_true) @ direction
    angle = np.arctan2(np.linalg.norm(np.cross(b, b_true)), b @ b_true)
    first = np.cross(b, [1.0, 0.0, 0.0] if abs(b[0]) < 0.9 else [0.0, 1.0, 0.0])
    first /= np.linalg.norm(first)
    plane = np.column_stack((first, np.cross(b, first)))
    delta = plane.T @ (b_true - b)
    norm = np.linalg.norm(delta)
    if norm > 0.0:
        delta *= angle / norm
    cross = np.array([[0.0, -b[2], b[1]], [b[2], 0.0, -b[0]], [-b[1], b[0], 0.0]])
    covariance = plane.T @ cross @ p[:3, :3] @ cross.T @ plane
    return np.degrees(angle), float(delta @ np.linalg.solve(covariance, delta))


def _run(run, scenario, ticks: int, sensors: slice = slice(None)):
    """Run one filter.

    Returns per tick (attitude error in deg, 6-state NEES, Sun direction error in
    deg, 2-dof NEES of the Sun direction error) and the final state.
    """
    q, w, p, truth, w_true, readings, sun, nadir = scenario
    history = []
    for k in range(ticks):
        row = readings[k].copy()
        hidden = np.ones(row.size, dtype=bool)
        hidden[sensors] = False
        row[hidden] = np.nan  # a NaN reading is skipped: that sensor is absent
        q, w, p = (np.asarray(x) for x in run(q, w, p, row, sun, nadir))
        error = np.concatenate((_qlog(_qmul(truth[k], _qinv(q))), w_true - w))
        history.append(
            (
                np.degrees(np.linalg.norm(error[:3])),
                float(error @ np.linalg.solve(p, error)),
                *_direction_error(q, p, truth[k], sun),
            )
        )
    return np.array(history), (q, w, p)


def _first_tick_below(history: np.ndarray, column: int, limit: float) -> int:
    below = np.nonzero(history[:, column] < limit)[0]
    return int(below[0]) + 1 if below.size else 10**6


def test_cross_terms_complete_the_second_order_spread_of_the_sigma_points() -> None:
    """Numpy only: which part of ``(1/2) tr(H P H P)`` the unscented transform holds.

    For ``z = (1/2) e^T H e`` and a Gaussian ``e`` with covariance ``P = C C^T``
    the variance is ``(1/2) tr(H P H P) = (1/2) sum_ij M_ij^2``, ``M = C^T H C``.
    The 2n + 1 sigma points (alpha = 1, beta = 2, kappa = 0, so gamma^2 = n)
    give ``(n / 4) sum_i M_ii^2 + (1/4) tr(M)^2``: the diagonal terms, weighted
    at least as much as the Gaussian 1/2, and no off-diagonal term. Adding
    ``sum_{i<j} M_ij^2`` therefore covers the Gaussian value without counting
    any part twice.
    """
    rng = np.random.default_rng(5)
    n = 6
    for _ in range(20):
        a = rng.normal(size=(n, n))
        p = a @ a.T + np.eye(n)
        h = rng.normal(size=(n, n))
        h = h + h.T
        c = np.linalg.cholesky(p)
        m = c.T @ h @ c
        gaussian = 0.5 * np.trace(h @ p @ h @ p)

        points = [np.zeros(n)]
        points += [sign * np.sqrt(n) * c[:, i] for sign in (1.0, -1.0) for i in range(n)]
        z = np.array([0.5 * x @ h @ x for x in points])
        w_m = np.full(2 * n + 1, 0.5 / n)
        w_m[0] = 0.0
        w_c = w_m.copy()
        w_c[0] = 2.0
        unscented = float(w_c @ (z - w_m @ z) ** 2)
        np.testing.assert_allclose(
            unscented, 0.25 * n * np.sum(np.diag(m) ** 2) + 0.25 * np.trace(m) ** 2, rtol=1e-12
        )

        cross = float(np.sum(np.triu(m, 1) ** 2))
        np.testing.assert_allclose(cross, gaussian - 0.5 * np.sum(np.diag(m) ** 2), rtol=1e-12)
        assert unscented + cross >= gaussian

        # The four-point second difference half-way between sigma points is n M_ij.
        i, j = 1, 4
        u, v = points[1 + i], points[1 + j]
        corners = [0.5 * (su * u + sv * v) for su in (1.0, -1.0) for sv in (1.0, -1.0)]
        values = [0.5 * x @ h @ x for x in corners]
        np.testing.assert_allclose(
            values[0] - values[1] - values[2] + values[3], n * m[i, j], rtol=1e-10
        )


@pytest.mark.parametrize("kind", FILTERS)
@pytest.mark.parametrize("backend", BACKENDS)
def test_underweighted_fine_sensor_update_matches_numpy_reference(backend: str, kind: str) -> None:
    """One tick, fine Sun + fine Earth sensor, prior sigma 0.5 rad."""
    sigma = 0.5
    run = _package_step(backend, kind, with_gyro=False, underweighting=True)
    plain = _package_step(backend, kind, with_gyro=False)
    for seed in range(6):
        q, w, p, _, _, readings, sun, nadir = _scenario(seed, sigma, 1)
        added: list[float] = []
        q_ref, w_ref, p_ref, _ = _reference_step(
            q, w, p, ("fss", "fes"), [readings[0, 3:5], readings[0, 5:7]], sun, nadir,
            underweighting=True, added=added,
        )
        # The case is meaningful: the added term is far above the sensor noise ...
        assert len(added) == 2 and min(added) > 10.0
        q1, w1, p1 = run(q, w, p, readings[0], sun, nadir)
        assert _angle(q1, q_ref) < 1e-9
        np.testing.assert_allclose(w1, w_ref, atol=1e-9)
        np.testing.assert_allclose(p1, p_ref, atol=1e-8 * np.abs(p_ref).max())
        # ... and the result is not the plain update.
        assert _angle(plain(q, w, p, readings[0], sun, nadir)[0], q_ref) > 1e-5


@pytest.mark.parametrize("kind", FILTERS)
@pytest.mark.parametrize("backend", BACKENDS)
def test_tight_prior_tracking_changes_little(backend: str, kind: str) -> None:
    """Gyro + fine Sun + fine Earth from a 0.02 rad prior, 40 ticks.

    The added term scales with the fourth power of the attitude uncertainty. At
    0.02 rad it is still comparable with the 1 mrad sensor noise for the first
    ticks; once the filter has converged it is about 1e-8 of the noise.
    """
    sigma, ticks = 0.02, 40
    on = _package_step(backend, kind, with_gyro=True, underweighting=True)
    off = _package_step(backend, kind, with_gyro=True)
    for seed in range(5):
        scenario = _scenario(seed, sigma, ticks)
        _, state_on = _run(on, scenario, ticks)
        _, state_off = _run(off, scenario, ticks)
        # Measured: 2e-7 rad and 3e-3 of the largest covariance entry at most.
        assert _angle(state_on[0], state_off[0]) < 1e-6
        assert np.abs(state_on[2] - state_off[2]).max() < 1e-2 * np.abs(state_off[2]).max()


@pytest.mark.parametrize("kind", FILTERS)
@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("off_boresight", (False, True), ids=("near", "off_boresight"))
def test_two_sensor_acquisition_from_one_radian_is_quick_and_consistent(
    backend: str, kind: str, off_boresight: bool
) -> None:
    """20 seeds, gyro + fine Sun + fine Earth, prior sigma 1 rad, 60 ticks.

    Fully observable, so the total attitude error and the 6-state NEES apply.
    """
    sigma, ticks, check = 1.0, 60, 30
    on = _package_step(backend, kind, with_gyro=True, underweighting=True)
    acquired, nees = [], []
    for seed in range(SEEDS):
        scenario = _scenario(seed, sigma, 300 if off_boresight else ticks, off_boresight)
        history, _ = _run(on, scenario, ticks)
        acquired.append(_first_tick_below(history, 0, 1.0))
        nees.append(history[check - 1, 1])
    above = int(np.sum(np.array(nees) > CHI2_6_99))
    if off_boresight:
        # Measured: 19 runs below 1 deg within 5 ticks and one, which starts 169 deg
        # off, after 30. That run is also the only one above the 99% bound at tick 30.
        # With the switch off: 70 and 43 ticks, 3 runs above the bound (not asserted).
        assert sorted(acquired)[-2] <= 8
        assert max(acquired) <= 40
        assert above <= 1
    else:
        # Measured: every run below 1 deg within 5 ticks, none above the bound.
        assert max(acquired) <= 8
        assert above == 0
    assert 2.0 < np.median(nees) < 9.0  # 5.3 is nominal


@pytest.mark.parametrize("kind", FILTERS)
@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("sigma", (0.5, 1.0))
def test_single_fine_sun_sensor_finds_the_sun_direction(
    backend: str, kind: str, sigma: float
) -> None:
    """20 seeds, gyro + fine Sun sensor only, 60 ticks, judged on the Sun direction.

    The rotation about the Sun line is not observable with one direction
    sensor, so the total attitude error and the 6-state NEES are not used.
    """
    ticks = 60
    on = _package_step(backend, kind, with_gyro=True, underweighting=True)
    acquired, final, nees_early, nees_final = [], [], [], []
    for seed in range(SEEDS):
        scenario = _scenario(seed, sigma, 300)
        history, _ = _run(on, scenario, ticks, GYRO_AND_SUN)
        acquired.append(_first_tick_below(history, 2, 0.1))
        final.append(history[-1, 2])
        nees_early.append(history[9, 3])
        nees_final.append(history[-1, 3])
    # The Sun direction is found quickly and to sensor accuracy (1 mrad noise) ...
    assert max(acquired) <= 20
    assert max(final) < 0.1
    # ... and its covariance is consistent: at most one run above the 99% bound,
    # also at tick 10, while the filter is still converging.
    assert int(np.sum(np.array(nees_early) > CHI2_2_99)) <= 1
    assert int(np.sum(np.array(nees_final) > CHI2_2_99)) <= 1
    assert np.mean(nees_final) < 4.0  # 2 is nominal
