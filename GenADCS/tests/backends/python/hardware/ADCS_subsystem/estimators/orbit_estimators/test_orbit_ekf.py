"""Orbit EKF against independent references.

* The J2 gravity gradient is checked against central differences of the
  repository's J-gravity acceleration kernel (separate code).
* The RK4 state transition matrix is checked against central differences of
  an RK4 step written in this test.
* Filter consistency uses truths generated here: Kepler's equation solved by
  Newton iteration (point-mass case) and a SciPy DOP853 integration of the
  J2 acceleration kernel (J2 case). Readings are drawn here with a seeded RNG.
  The NEES test follows Bar-Shalom, Li & Kirubarajan (2001), sec. 5.4.
"""

import numpy as np
import pytest
from scipy.integrate import solve_ivp
from scipy.stats import chi2

from GenADCS.backends.python.environment.gravity.j_gravity_model import (
    EARTH_MU_M3_S2,
    EARTH_REFERENCE_RADIUS_M,
    EARTH_ZONAL_COEFFICIENTS,
    gravity_acceleration_inertial_m_s2,
)
from GenADCS.backends.python.hardware.ADCS_subsystem import OrbitEKF
from GenADCS.backends.python.hardware.ADCS_subsystem.estimator.orbit_estimator import (
    rk4_state_and_stm,
    two_body_derivative,
    two_body_gradient,
)

MU = EARTH_MU_M3_S2
J2_ONLY = np.array([EARTH_ZONAL_COEFFICIENTS[0], 0.0, 0.0, 0.0, 0.0])
POINT_MASS = np.zeros(5)
JD = 2461000.5
SIGMA_R, SIGMA_V = 10.0, 0.1
NOISE = np.diag([SIGMA_R**2] * 3 + [SIGMA_V**2] * 3)
P0 = np.diag([1.0e3**2] * 3 + [1.0**2] * 3)
POSITIONS = (
    np.array([6.878e6, 0.0, 0.0]),
    np.array([3.1e6, -4.2e6, 4.5e6]),
    np.array([-1.0e6, 2.0e6, -6.6e6]),
)


def _accel(r: np.ndarray, zonals: np.ndarray) -> np.ndarray:
    return gravity_acceleration_inertial_m_s2(r, JD, MU, EARTH_REFERENCE_RADIUS_M, zonals)


def _rk4_reference(x: np.ndarray, h: float, zonals: np.ndarray) -> np.ndarray:
    def f(s: np.ndarray) -> np.ndarray:
        return np.concatenate((s[3:], _accel(s[:3], zonals)))

    k1 = f(x)
    k2 = f(x + 0.5 * h * k1)
    k3 = f(x + 0.5 * h * k2)
    k4 = f(x + h * k3)
    return x + h / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)


def _kepler_state(t: float) -> np.ndarray:
    """Two-body state at t from fixed elements, by Newton's method on E."""
    a, e, inc, raan, argp, m0 = 6.878e6, 0.01, np.radians(51.6), 0.3, 1.1, 0.2
    n = np.sqrt(MU / a**3)
    mean = m0 + n * t
    ecc = mean
    for _ in range(30):
        ecc -= (ecc - e * np.sin(ecc) - mean) / (1.0 - e * np.cos(ecc))
    cos_e, sin_e = np.cos(ecc), np.sin(ecc)
    root = np.sqrt(1.0 - e * e)
    r_pf = a * np.array([cos_e - e, root * sin_e, 0.0])
    v_pf = np.sqrt(MU * a) / (a * (1.0 - e * cos_e)) * np.array([-sin_e, root * cos_e, 0.0])

    def rz(angle: float) -> np.ndarray:
        c, s = np.cos(angle), np.sin(angle)
        return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])

    def rx(angle: float) -> np.ndarray:
        c, s = np.cos(angle), np.sin(angle)
        return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])

    rotation = rz(raan) @ rx(inc) @ rz(argp)
    return np.concatenate((rotation @ r_pf, rotation @ v_pf))


@pytest.mark.parametrize("degree,zonals", ((0, POINT_MASS), (2, J2_ONLY)))
@pytest.mark.parametrize("position", POSITIONS)
def test_derivative_matches_the_gravity_kernel(degree, zonals, position) -> None:
    x = np.concatenate((position, [1.0, 7.5e3, -3.0]))
    derivative = two_body_derivative(x, degree)
    np.testing.assert_array_equal(derivative[:3], x[3:])
    np.testing.assert_allclose(derivative[3:], _accel(position, zonals), rtol=1e-13, atol=1e-15)


@pytest.mark.parametrize("degree,zonals", ((0, POINT_MASS), (2, J2_ONLY)))
@pytest.mark.parametrize("position", POSITIONS)
def test_gravity_gradient_matches_central_differences(degree, zonals, position) -> None:
    step = 1.0
    numeric = np.empty((3, 3))
    for j in range(3):
        delta = np.zeros(3)
        delta[j] = step
        numeric[:, j] = (_accel(position + delta, zonals) - _accel(position - delta, zonals)) / (2 * step)
    analytic = two_body_gradient(position, degree)
    np.testing.assert_allclose(analytic, numeric, rtol=0, atol=1e-9 * np.abs(numeric).max())
    np.testing.assert_allclose(analytic, analytic.T, rtol=0, atol=1e-20)


@pytest.mark.parametrize("dt", (1.0, 10.0, 60.0))
def test_rk4_state_and_stm_match_an_independent_rk4_step(dt: float) -> None:
    x = np.concatenate((POSITIONS[1], [-5.0e3, -4.0e3, 2.0e3]))
    x_next, phi = rk4_state_and_stm(x, dt, 2)
    np.testing.assert_allclose(x_next, _rk4_reference(x, dt, J2_ONLY), rtol=1e-14, atol=1e-8)
    scale = np.array([100.0] * 3 + [1.0] * 3)
    numeric = np.empty((6, 6))
    for j in range(6):
        delta = np.zeros(6)
        delta[j] = scale[j]
        numeric[:, j] = (
            _rk4_reference(x + delta, dt, J2_ONLY) - _rk4_reference(x - delta, dt, J2_ONLY)
        ) / (2 * scale[j])
    np.testing.assert_allclose(phi, numeric, rtol=0, atol=1e-9 * max(1.0, dt))
    # 0.2.2 returned the blocks of Phi transposed in place. The difference is
    # O(dt^3): below 1e-9 at dt <= 10 s, about 1.5e-7 at 60 s.
    blockwise = phi.copy()
    for rows in (slice(0, 3), slice(3, 6)):
        for cols in (slice(0, 3), slice(3, 6)):
            blockwise[rows, cols] = phi[rows, cols].T
    if dt >= 60.0:
        assert np.abs(blockwise - numeric).max() > 100 * np.abs(phi - numeric).max()


def _run_filter(truths, times, degree, seed, q=np.zeros((6, 6))):
    rng = np.random.default_rng(seed)
    chol_p0 = np.linalg.cholesky(P0)
    chol_r = np.linalg.cholesky(NOISE)
    x0 = truths[0] + chol_p0 @ rng.standard_normal(6)
    estimator = OrbitEKF(x0[:3], x0[3:], P0, q, gravity_degree=degree)
    estimate = estimator.prepare()
    nees = np.empty(len(times))
    errors = np.empty((len(times), 6))
    previous = times[0]
    for k, (t, truth) in enumerate(zip(times, truths)):
        reading = truth + chol_r @ rng.standard_normal(6)
        estimate = estimator.update(estimate, [reading], [NOISE], t - previous, JD + t / 86400.0)
        previous = t
        error = np.concatenate((estimate.position, estimate.velocity)) - truth
        errors[k] = error
        nees[k] = error @ np.linalg.solve(estimate.covariance, error)
    return nees, errors


def _assert_nees_consistent(nees: np.ndarray) -> None:
    runs = nees.shape[0]
    lower, upper = chi2.ppf([0.025, 0.975], 6 * runs) / runs
    average = nees.mean(axis=0)
    inside = np.mean((average > lower) & (average < upper))
    assert inside >= 0.9, (inside, average.min(), average.max())
    # Errors are strongly correlated in time, so the time mean is held to the
    # same per-step band rather than a tighter one.
    assert lower < average.mean() < upper


def test_ekf_is_consistent_on_a_keplerian_truth() -> None:
    times = np.arange(0.0, 1200.0 + 1e-9, 10.0)
    truths = np.array([_kepler_state(t) for t in times])
    runs = [_run_filter(truths, times, 0, seed) for seed in range(20)]
    nees = np.array([r[0] for r in runs])
    errors = np.array([r[1] for r in runs])
    _assert_nees_consistent(nees)
    # From a 1 km / 1 m/s prior the error falls well below the prior sigma.
    final_position = np.sqrt(np.mean(np.sum(errors[:, -1, :3] ** 2, axis=1)))
    assert final_position < 0.1 * 1.0e3


def test_ekf_is_consistent_on_a_j2_truth() -> None:
    times = np.arange(0.0, 1200.0 + 1e-9, 10.0)
    x0 = _kepler_state(0.0)
    solution = solve_ivp(
        lambda _, s: np.concatenate((s[3:], _accel(s[:3], J2_ONLY))),
        (0.0, times[-1]),
        x0,
        method="DOP853",
        t_eval=times,
        rtol=1e-12,
        atol=1e-6,
    )
    truths = solution.y.T
    nees = np.array([_run_filter(truths, times, 2, seed)[0] for seed in range(20)])
    _assert_nees_consistent(nees)


def test_first_update_does_not_predict_and_later_updates_add_q() -> None:
    x0 = _kepler_state(0.0)
    q = np.diag([4.0] * 3 + [1e-4] * 3)
    estimator = OrbitEKF(x0[:3], x0[3:], P0, q)
    estimate = estimator.update(estimator.prepare(), [np.full(6, np.nan)], [NOISE], 10.0, JD)
    np.testing.assert_array_equal(estimate.position, x0[:3])
    np.testing.assert_array_equal(estimate.covariance, P0)
    estimate = estimator.update(estimate, [np.full(6, np.nan)], [NOISE], 10.0, JD)
    x_next, phi = rk4_state_and_stm(x0, 10.0, 2)
    np.testing.assert_allclose(np.concatenate((estimate.position, estimate.velocity)), x_next, rtol=1e-15)
    np.testing.assert_allclose(estimate.covariance, phi @ P0 @ phi.T + q, rtol=1e-12)


def test_one_update_equals_the_closed_form_kalman_update() -> None:
    x0 = _kepler_state(0.0)
    p = P0.copy()
    p[0, 3] = p[3, 0] = 20.0
    estimator = OrbitEKF(x0[:3], x0[3:], p, np.zeros((6, 6)))
    z = x0 + np.array([30.0, -20.0, 10.0, 0.3, -0.1, 0.2])
    estimate = estimator.update(estimator.prepare(), [z], [NOISE], 0.0, JD)
    gain = p @ np.linalg.inv(p + NOISE)
    np.testing.assert_allclose(
        np.concatenate((estimate.position, estimate.velocity)), x0 + gain @ (z - x0), rtol=1e-14
    )
    np.testing.assert_allclose(estimate.covariance, (np.eye(6) - gain) @ p, rtol=1e-9, atol=1e-12)


def test_two_receivers_equal_the_stacked_update() -> None:
    x0 = _kepler_state(0.0)
    estimator = OrbitEKF(x0[:3], x0[3:], P0, np.zeros((6, 6)))
    z1 = x0 + 5.0
    z2 = x0 - 3.0
    noise2 = NOISE * 2.5
    estimate = estimator.update(estimator.prepare(), [z1, z2], [NOISE, noise2], 0.0, JD)
    h = np.vstack((np.eye(6), np.eye(6)))
    r = np.zeros((12, 12))
    r[:6, :6] = NOISE
    r[6:, 6:] = noise2
    gain = P0 @ h.T @ np.linalg.inv(h @ P0 @ h.T + r)
    expected = x0 + gain @ (np.concatenate((z1, z2)) - h @ x0)
    np.testing.assert_allclose(np.concatenate((estimate.position, estimate.velocity)), expected, rtol=1e-13)
    np.testing.assert_allclose(estimate.covariance, (np.eye(6) - gain @ h) @ P0, rtol=1e-8, atol=1e-10)


def test_invalid_configuration_is_rejected() -> None:
    x0 = _kepler_state(0.0)
    with pytest.raises(ValueError, match="6x6"):
        OrbitEKF(x0[:3], x0[3:], np.eye(5), np.zeros((6, 6)))
    with pytest.raises(ValueError, match="6x6"):
        OrbitEKF(x0[:3], x0[3:], P0, np.zeros((3, 3)))
    with pytest.raises(ValueError, match="positive semidefinite"):
        OrbitEKF(x0[:3], x0[3:], -P0, np.zeros((6, 6)))
    with pytest.raises(ValueError, match="gravity_degree"):
        OrbitEKF(x0[:3], x0[3:], P0, np.zeros((6, 6)), gravity_degree=3)
    with pytest.raises(ValueError, match="finite"):
        OrbitEKF(np.array([np.nan, 0.0, 0.0]), x0[3:], P0, np.zeros((6, 6)))
