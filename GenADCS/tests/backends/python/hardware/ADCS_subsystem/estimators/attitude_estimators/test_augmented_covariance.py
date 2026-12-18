"""The augmented parameters walk independently but remain correlated with attitude.

``propagate_covariance`` updates only the blocks that a prediction changes.
These tests compare it, and both predictors that call it, with the dense
``Phi P Phi^T + Q`` whose parameter rows are identity rows, and check that a
full transition or noise matrix cannot be passed to it.
"""

import os
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any, cast

import numpy as np
import pytest
from numba import config

import GenADCS
from GenADCS.backends.python.hardware.ADCS_subsystem.estimator.attitude_estimator.augmented_attitude_mekf import (
    predict_augmented,
)
from GenADCS.backends.python.hardware.ADCS_subsystem.estimator.attitude_estimator.augmented_process import (
    predict_mekf,
    propagate_covariance,
)
from GenADCS.backends.python.hardware.ADCS_subsystem.estimator.attitude_estimator.process_model import (
    ENVIRONMENT_SIZE,
    GRAVITY_GRADIENT,
    RESIDUAL_DIPOLE,
    process_model,  # pyright: ignore[reportUnknownVariableType]
)

# Sensor-bias states, then whether inertia, residual dipole and external
# torque are estimated. "all" has 24 states, the largest layout.
LAYOUTS: dict[str, tuple[int, bool, bool, bool]] = {
    "biases": (3, False, False, False),
    "inertia": (0, True, False, False),
    "dipole": (0, False, True, False),
    "torque": (0, False, False, True),
    "all": (6, True, True, True),
}
INERTIA = np.array([[0.1, 0.002, 0.0], [0.002, 0.12, -0.001], [0.0, -0.001, 0.08]])
DT = 0.5


def _dense(
    top: np.ndarray, p: np.ndarray, noise: np.ndarray, parameter_noise: np.ndarray
) -> np.ndarray:
    """The full product, with identity rows and independent noise for the parameters."""
    n = p.shape[0]
    phi = np.eye(n)
    phi[:6] = top
    added = np.zeros((n, n))
    added[:6, :6] = noise
    added[6:, 6:] = np.diag(parameter_noise)
    full = phi @ p @ phi.T + added
    return 0.5 * (full + full.T)


def _covariance(rng: np.random.Generator, n: int) -> np.ndarray:
    raw = rng.normal(size=(n, n))
    p = raw @ raw.T
    return 0.5 * (p + p.T)


@pytest.mark.parametrize("n", range(6, 25))
@pytest.mark.parametrize("asymmetric", [False, True])
def test_prediction_keeps_parameter_correlations(n: int, asymmetric: bool) -> None:
    rng = np.random.default_rng(857 + n)
    p = _covariance(rng, n)
    if asymmetric:
        p[-1, 2] += 1e-6
    top = np.eye(6, n) + 0.01 * rng.normal(size=(6, n))
    noise = np.diag(rng.random(6)) + 0.01
    parameter_noise = rng.random(n - 6)
    before = p.copy()
    expected = _dense(top, p, noise, parameter_noise)

    prediction = propagate_covariance(top, p, noise, parameter_noise)
    np.testing.assert_allclose(prediction, expected, rtol=2e-14, atol=2e-14)
    np.testing.assert_array_equal(prediction, prediction.T)
    np.testing.assert_array_equal(p, before)
    assert not np.shares_memory(p, prediction)


def _layout(name: str, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """``aug_meta`` and a parameter vector for one of the layouts."""
    biases, inertia, dipole, torque = LAYOUTS[name]
    first_dipole = biases + 6 * inertia
    first_torque = first_dipole + 3 * dipole
    size = first_torque + 3 * torque
    meta = np.array(
        [biases, inertia, biases, dipole, first_dipole, torque, first_torque, size],
        dtype=np.int64,
    )
    state = np.zeros(size)
    state[:biases] = 1e-3 * rng.normal(size=biases)
    if inertia:
        state[biases : biases + 6] = [0.11, 0.09, 0.14, 0.004, -0.003, 0.002]
    if dipole:
        state[first_dipole : first_dipole + 3] = 0.05 * rng.normal(size=3)
    if torque:
        state[first_torque : first_torque + 3] = 1e-4 * rng.normal(size=3)
    return meta, state


def _predictor(
    kind: str, name: str, rng: np.random.Generator
) -> tuple[Callable[[np.ndarray], np.ndarray], np.ndarray]:
    """One predictor as a function of the prior covariance, and its parameter noise."""
    meta, state = _layout(name, rng)
    q = rng.normal(size=4)
    q /= np.linalg.norm(q)
    w = 0.05 * rng.normal(size=3)
    root = rng.normal(size=(3, 3))
    psd = 1e-6 * (root @ root.T)
    aug_psd = 1e-4 * (0.1 + rng.random(state.size))
    field = 3e-5 * rng.normal(size=3)

    if kind == "standalone":
        torque = 1e-4 * rng.normal(size=3)
        momentum = 1e-3 * rng.normal(size=3)

        def standalone(p: np.ndarray) -> np.ndarray:
            return predict_augmented(
                q, w, state, p, psd, aug_psd, meta, INERTIA, torque, momentum, field, DT
            )[3]

        return standalone, aug_psd * DT

    # The simulation's predictor, with two wheels, three magnetorquers,
    # command noise, gravity gradient and a residual dipole.
    model = process_model(  # pyright: ignore[reportUnknownVariableType]
        1,
        GRAVITY_GRADIENT | RESIDUAL_DIPOLE,
        INERTIA,
        np.array([[1.0, 0.0, 0.0], [0.0, 0.6, 0.8]]),
        np.array([2e-4, 3e-4]),
        np.eye(3),
        np.array([1e-5, 2e-5, 1e-3, 1e-3, 2e-3]),
        np.zeros((0, 3)),
        np.zeros((0, 3)),
        np.zeros(0),
        np.zeros(0),
        np.zeros((0, 3)),
        np.array([0.01, -0.02, 0.005]),
        3.986004415e14,
    )
    start = np.zeros(ENVIRONMENT_SIZE)
    start[:3] = 7.0e6 * np.array([0.6, 0.0, 0.8])
    start[3:6] = [0.0, 7500.0, 0.0]
    start[6:9] = field
    end = start.copy()
    end[:3] += start[3:6] * DT
    commands = np.concatenate([1e-4 * rng.normal(size=2), 0.1 * rng.normal(size=3)])
    inputs = (commands, 1e-3 * rng.normal(size=2), start, end)

    def simulation(p: np.ndarray) -> np.ndarray:
        return predict_mekf(q, w, state, p, psd, aug_psd, meta, model, inputs, DT)[3]  # pyright: ignore[reportUnknownArgumentType]

    return simulation, aug_psd * DT


@pytest.mark.parametrize("name", LAYOUTS)
@pytest.mark.parametrize("kind", ["standalone", "simulation"])
def test_predictors_match_the_dense_product(kind: str, name: str) -> None:
    """Measure Phi and Q of a predictor from simple priors, then compare a random prior."""
    rng = np.random.default_rng(949)
    predict, parameter_noise = _predictor(kind, name, rng)
    n = 6 + parameter_noise.size

    # A zero prior returns Q: no terms between the six states and the
    # parameters, and the configured random walk on the parameter diagonal.
    added = predict(np.zeros((n, n)))
    np.testing.assert_array_equal(added[:6, 6:], 0.0)
    np.testing.assert_array_equal(added[6:, 6:], np.diag(parameter_noise))

    # A unit variance on one parameter returns that column of Phi. Unit
    # variance on a sum with the first parameter then gives the first six.
    top = np.zeros((6, n))
    for m in range(6, n):
        prior = np.zeros((n, n))
        prior[m, m] = 1.0
        top[:, m] = predict(prior)[:6, m]
    for k in range(6):
        prior = np.zeros((n, n))
        prior[k, k] = prior[k, 6] = prior[6, k] = prior[6, 6] = 1.0
        top[:, k] = predict(prior)[:6, 6] - top[:, 6]
    assert np.all(np.abs(np.diag(top[:, :6])) > 0.5)

    p = _covariance(rng, n)
    prediction = predict(p)
    np.testing.assert_allclose(
        prediction, _dense(top, p, added[:6, :6], parameter_noise), rtol=1e-12, atol=1e-12
    )
    np.testing.assert_array_equal(prediction, prediction.T)
    # The identity rows: a parameter block only gains the parameter noise.
    np.testing.assert_array_equal(prediction[6:, 6:], p[6:, 6:] + np.diag(parameter_noise))


def _check_full_matrices_are_rejected() -> None:
    """The call that PR #904 allowed, with n x n matrices, must not run."""
    n = 9
    rng = np.random.default_rng(904)
    p = _covariance(rng, n)
    top = np.eye(6, n) + 0.01 * rng.normal(size=(6, n))
    phi = np.eye(n)
    phi[:6] = top
    # A decaying parameter and a noise term between a rate and a parameter:
    # the two cases that gave a wrong covariance without an error.
    phi[7, 7] = 0.9
    full_noise = 0.1 * np.eye(n)
    full_noise[4, 7] = full_noise[7, 4] = 0.01
    noise = 0.1 * np.eye(6)
    parameter_noise = np.full(n - 6, 0.1)

    with pytest.raises(ValueError, match="six attitude and rate rows"):
        propagate_covariance(phi, p, noise, parameter_noise)
    with pytest.raises(ValueError, match="6 x 6 attitude and rate block"):
        propagate_covariance(top, p, full_noise, parameter_noise)
    # Off-diagonal parameter noise has no place in the interface either.
    with pytest.raises(ValueError, match="one variance per parameter"):
        propagate_covariance(top, p, noise, np.diag(parameter_noise))
    with pytest.raises(ValueError, match="one variance per parameter"):
        propagate_covariance(top, p, noise, np.full(n, 0.1))
    with pytest.raises(ValueError, match="covariance must be n x n"):
        propagate_covariance(top, p[:, :8], noise, parameter_noise)
    with pytest.raises(TypeError):
        propagate_covariance(phi, p, full_noise)  # pyright: ignore[reportCallIssue]
    assert propagate_covariance(top, p, noise, parameter_noise).shape == (n, n)


def test_full_matrices_are_rejected() -> None:
    _check_full_matrices_are_rejected()


@pytest.mark.parametrize("disabled", ["1", "0"], ids=["numba_off", "numba_on"])
def test_full_matrices_are_rejected_with_numba_on_and_off(disabled: str) -> None:
    """Run the check in a new interpreter: the suite itself runs in one mode only."""
    root = Path(GenADCS.__file__).resolve().parents[1]
    env = dict(os.environ, NUMBA_DISABLE_JIT=disabled)
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(root), env.get("PYTHONPATH")]))
    done = subprocess.run(
        [sys.executable, __file__, disabled], env=env, capture_output=True, text=True, check=False
    )
    assert done.returncode == 0, done.stdout + done.stderr


if __name__ == "__main__":
    assert bool(cast(Any, config).DISABLE_JIT) == (sys.argv[1] == "1")
    _check_full_matrices_are_rejected()
