"""Direct covariance references for the innovation factor used by both SRUKFs."""

import os
import subprocess
import sys
from pathlib import Path
from typing import Any, cast

import numpy as np
import pytest
from numba import config

import GenADCS
from GenADCS.backends.python.hardware.ADCS_subsystem.estimator.attitude_estimator.attitude_sequential_srukf import (
    srukf_gain,
)
from GenADCS.backends.python.hardware.ADCS_subsystem.estimator.attitude_estimator.innovation import (
    whiten_in_place,
)


@pytest.mark.parametrize("states", [6, 12])
@pytest.mark.parametrize("width", [1, 2, 3])
@pytest.mark.parametrize("central", [2.0, -0.25])
def test_gain_and_whitening_match_full_covariance(states: int, width: int, central: float) -> None:
    rng = np.random.default_rng(858)
    count = 2 * states + 1
    dx = rng.normal(size=(count, states))
    dz = rng.normal(size=(count, width))
    weights = np.full(count, 0.5 / states)
    weights[0] = central
    noise = np.tril(np.ones((width, width))) + np.eye(width)
    # Strong row scaling forces pivoting in a general LU solve.
    scale = np.geomspace(1e-6, 1.0, width)
    dz *= scale
    noise *= scale[:, None]
    covariance = dz.T @ np.diag(weights) @ dz + noise @ noise.T
    cross = dx.T @ np.diag(weights) @ dz
    solution = srukf_gain(dx, dz, weights, noise)
    assert solution is not None
    factor, gain = solution
    np.testing.assert_array_equal(factor, np.tril(factor))
    np.testing.assert_allclose(factor @ factor.T, covariance, rtol=1e-12)
    np.testing.assert_allclose(gain, np.linalg.solve(covariance, cross.T).T, rtol=1e-11)
    residual = scale * rng.normal(size=width)
    whitened = residual.copy()
    whiten_in_place(factor, whitened)
    expected_nis = residual @ np.linalg.solve(covariance, residual)
    np.testing.assert_allclose(whitened @ whitened, expected_nis, rtol=1e-12)


def test_rank_deficient_qr_still_checks_the_updated_factor() -> None:
    # The central point restores the missing second direction after QR.
    dx = np.eye(3)
    dz = np.array([[0.0, 2.0], [1.0, 0.0], [-1.0, 0.0]])
    noise = np.zeros((2, 2))
    weights = np.array([1.0, 0.5, 0.5])
    solution = srukf_gain(dx, dz, weights, noise)
    assert solution is not None
    factor, gain = solution
    np.testing.assert_allclose(factor, np.diag([1.0, 2.0]))
    np.testing.assert_allclose(gain, [[0.0, 0.5], [0.5, 0.0], [-0.5, 0.0]])
    weights[0] = 0.0
    assert srukf_gain(dx, dz, weights, noise) is None


def _exact_case(central: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Deviations and weights whose cross covariance has no rounding in any order."""
    rng = np.random.default_rng(949)
    dx = rng.integers(-4, 5, size=(13, 6)).astype(np.float64)
    dz = rng.integers(-8, 9, size=(13, 3)) / 8.0
    weights = np.full(13, 0.25)
    weights[0] = central
    noise = np.tril(rng.integers(1, 4, size=(3, 3)) / 4.0)
    return dx, dz, weights, noise


def _check_finite_gain_is_the_plain_solve() -> None:
    """The finite test changes no number: the gain is the two substitutions, bit for bit."""
    for central in (2.0, -0.25):
        dx, dz, weights, noise = _exact_case(central)
        solution = srukf_gain(dx, dz, weights, noise)
        assert solution is not None
        factor, gain = solution
        expected = (dx.T * weights) @ dz
        for row in expected:
            for i in range(3):
                value = row[i]
                for j in range(i):
                    value -= factor[i, j] * row[j]
                row[i] = value / factor[i, i]
            for i in range(2, -1, -1):
                value = row[i]
                for j in range(i + 1, 3):
                    value -= factor[j, i] * row[j]
                row[i] = value / factor[i, i]
        assert np.all(np.isfinite(gain))
        np.testing.assert_array_equal(gain, expected)


def _check_nonfinite_gain_is_rejected() -> None:
    """Non-finite state deviations with finite predicted readings, and an overflow."""
    match = "UKF covariance must be finite"
    # With Numba off the NumPy scalars also warn about the NaN and the overflow.
    with np.errstate(invalid="ignore", over="ignore"):
        for value in (np.nan, np.inf, -np.inf):
            for index in ((0, 0), (5, 4), (12, 3)):
                dx, dz, weights, noise = _exact_case(2.0)
                dx[index] = value
                with pytest.raises(ValueError, match=match):
                    srukf_gain(dx, dz, weights, noise)
        # The first test of PR #901: one state, one reading.
        dx = np.eye(3)
        dx[0, 0] = np.nan
        with pytest.raises(ValueError, match=match):
            srukf_gain(dx, np.ones((3, 1)), np.ones(3), np.eye(1))
        # A finite cross covariance over an innovation variance of about
        # 1e-200: a gain of about 1e200 is returned, one of about 1e350 is not.
        dx, dz, weights, noise = _exact_case(2.0)
        solution = srukf_gain(1e100 * dx, 1e-100 * dz, weights, 1e-100 * noise)
        assert solution is not None
        assert np.all(np.isfinite(solution[1]))
        with pytest.raises(ValueError, match=match):
            srukf_gain(1e250 * dx, 1e-100 * dz, weights, 1e-100 * noise)
        # The whitening used for the NIS has no test of its own.
        rhs = np.array([1.0, np.nan, 1.0])
        whiten_in_place(noise, rhs)
        assert np.isfinite(rhs[0])
        assert np.all(np.isnan(rhs[1:]))


def test_finite_gain_is_the_plain_solve() -> None:
    _check_finite_gain_is_the_plain_solve()


def test_nonfinite_gain_is_rejected() -> None:
    _check_nonfinite_gain_is_rejected()


@pytest.mark.parametrize("disabled", ["1", "0"], ids=["numba_off", "numba_on"])
def test_same_outcome_with_numba_on_and_off(disabled: str) -> None:
    """Run both checks in a new interpreter: the suite itself runs in one mode only."""
    root = Path(GenADCS.__file__).resolve().parents[1]
    env = dict(os.environ, NUMBA_DISABLE_JIT=disabled)
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(root), env.get("PYTHONPATH")]))
    done = subprocess.run(
        [sys.executable, __file__, disabled], env=env, capture_output=True, text=True, check=False
    )
    assert done.returncode == 0, done.stdout + done.stderr


if __name__ == "__main__":
    assert bool(cast(Any, config).DISABLE_JIT) == (sys.argv[1] == "1")
    _check_finite_gain_is_the_plain_solve()
    _check_nonfinite_gain_is_rejected()
