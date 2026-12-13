"""GNSS pass-through orbit estimator against closed-form references.

Expected values come from the readings, the sensor covariance and an
independent Earth-rotation-angle rotation (IAU 2000 ERA), never from another
backend.
"""

import numpy as np
import pytest
from scipy.stats import chi2

from GenADCS.backends.python.hardware.ADCS_subsystem import OrbitGNSS
from GenADCS.backends.python.hardware.ADCS_subsystem.estimator.orbit_estimator import (
    measurement_covariance,
)

J2000_JD = 2451545.0
NOISE = np.array(
    [
        [100.0, 20.0, 0.0, 1.0, 0.0, 0.0],
        [20.0, 64.0, 5.0, 0.0, 0.5, 0.0],
        [0.0, 5.0, 36.0, 0.0, 0.0, 0.2],
        [1.0, 0.0, 0.0, 0.04, 0.001, 0.0],
        [0.0, 0.5, 0.0, 0.001, 0.0225, 0.0],
        [0.0, 0.0, 0.2, 0.0, 0.0, 0.01],
    ]
)
ECEF_STD = np.array([3.0, 7.0, 11.0, 0.05, 0.2, 0.4])


def _era(jd_ut1: float) -> float:
    """IAU 2000 Earth rotation angle (rad)."""
    turns = 0.7790572732640 + 1.00273781191135448 * (jd_ut1 - J2000_JD)
    return 2.0 * np.pi * (turns % 1.0)


def _rz(angle: float) -> np.ndarray:
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def test_estimate_is_the_first_finite_reading_with_the_sensor_covariance() -> None:
    estimator = OrbitGNSS()
    estimate = estimator.prepare()
    assert not estimate.valid
    assert np.all(np.isnan(estimate.position))
    reading = np.array([6.9e6, 1.0e3, -2.0e3, 1.0, 7.6e3, 0.5])
    second = reading + 100.0
    estimate = estimator.update(
        estimate, [np.full(6, np.nan), reading, second], [NOISE, NOISE * 4, NOISE], 10.0, J2000_JD
    )
    assert estimate.valid
    np.testing.assert_array_equal(np.concatenate((estimate.position, estimate.velocity)), reading)
    np.testing.assert_array_equal(estimate.covariance, NOISE * 4)
    held = estimator.update(estimate, [np.full(6, np.nan)], [NOISE], 10.0, J2000_JD + 1e-3)
    np.testing.assert_array_equal(held.position, reading[:3])
    np.testing.assert_array_equal(held.covariance, NOISE * 4)
    assert held.to_dict()["julian_date"] == J2000_JD + 1e-3


def test_ecef_noise_rotation_matches_earth_rotation_at_j2000() -> None:
    # At J2000 precession vanishes and nutation is below 1e-4 rad, so the
    # ECEF-to-GCRF rotation is a z-rotation by the Earth rotation angle.
    noise = np.diag(ECEF_STD**2)
    rotation = _rz(_era(J2000_JD))
    expected = np.zeros((6, 6))
    expected[:3, :3] = rotation @ np.diag(ECEF_STD[:3] ** 2) @ rotation.T
    expected[3:, 3:] = rotation @ np.diag(ECEF_STD[3:] ** 2) @ rotation.T
    result = measurement_covariance(noise, True, J2000_JD)
    np.testing.assert_allclose(result[:3, :3], expected[:3, :3], rtol=0, atol=2e-4 * ECEF_STD[2] ** 2)
    np.testing.assert_allclose(result[3:, 3:], expected[3:, 3:], rtol=0, atol=2e-4 * ECEF_STD[5] ** 2)
    np.testing.assert_array_equal(result[:3, 3:], 0.0)
    estimator = OrbitGNSS(measurement_noise_frame="ecef")
    reading = np.array([7.0e6, 0.0, 0.0, 0.0, 7.5e3, 0.0])
    estimate = estimator.update(estimator.prepare(), [reading], [noise], 0.0, J2000_JD)
    np.testing.assert_array_equal(estimate.covariance, result)


@pytest.mark.parametrize("jd", (2451545.0, 2460000.25, 2461000.5))
def test_ecef_noise_rotation_preserves_eigenvalues_and_trace(jd: float) -> None:
    result = measurement_covariance(np.diag(ECEF_STD**2), True, jd)
    for block, std in ((result[:3, :3], ECEF_STD[:3]), (result[3:, 3:], ECEF_STD[3:])):
        np.testing.assert_allclose(np.sort(np.linalg.eigvalsh(block)), np.sort(std**2), rtol=1e-12)
        assert np.trace(block) == pytest.approx(np.sum(std**2), rel=1e-13)
        np.testing.assert_array_equal(block, block.T)


def test_sensor_frame_noise_is_used_unchanged_with_cross_terms() -> None:
    np.testing.assert_array_equal(measurement_covariance(NOISE, False, J2000_JD), NOISE)


def test_pass_through_error_is_nees_consistent() -> None:
    rng = np.random.default_rng(20261207)
    chol = np.linalg.cholesky(NOISE)
    truth = np.array([6.9e6, -1.0e5, 2.0e5, 10.0, 7.5e3, -200.0])
    estimator = OrbitGNSS()
    estimate = estimator.prepare()
    nees = []
    for _ in range(400):
        reading = truth + chol @ rng.standard_normal(6)
        estimate = estimator.update(estimate, [reading], [NOISE], 1.0, J2000_JD)
        error = np.concatenate((estimate.position, estimate.velocity)) - truth
        nees.append(error @ np.linalg.solve(estimate.covariance, error))
    total = float(np.sum(nees))
    lower, upper = chi2.ppf([0.025, 0.975], 6 * len(nees))
    assert lower < total < upper


def test_invalid_noise_frame_and_record_are_rejected() -> None:
    with pytest.raises(ValueError, match="measurement_noise_frame"):
        OrbitGNSS(measurement_noise_frame="itrs")
    with pytest.raises(ValueError, match="diagnostic"):
        OrbitGNSS(record=("estimated_attitude",))
    with pytest.raises(ValueError, match="same length"):
        OrbitGNSS().update(OrbitGNSS().prepare(), [np.zeros(6)], [NOISE, NOISE], 1.0, J2000_JD)
