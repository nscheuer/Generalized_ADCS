"""Closed-form gyro updates at a component limit, through the simulation API."""

from typing import Any

import numpy as np
import pytest

import GenADCS as g
from GenADCS.backends.python.hardware.ADCS_subsystem import estimator as est

Q = np.array([1.0, 0.0, 0.0, 0.0])
FILTERS = (
    est.AttitudeMEKF,
    est.AttitudeEKF,
    est.AttitudeSequentialUKF,
    est.AttitudeBatchedUKF,
    est.AttitudeSequentialSRUKF,
    est.AugmentedAttitudeMEKF,
    est.AugmentedAttitudeUKF,
    est.AugmentedAttitudeSRUKF,
)


def _first(
    backend: str, kind: Any, sign: int, prior: float, **options: Any
) -> tuple[Any, np.ndarray]:
    augmented = kind.__name__.startswith("Augmented")
    attitude_dim = 4 if kind is est.AttitudeEKF else 3
    variances = [1e-8] * attitude_dim + [0.01] * 3 + ([0.0025] * 3 if augmented else [])
    gyro = g.Gyroscope(
        np.zeros(3), Q, Q, 1.0, 0.0001 * np.eye(3), np.zeros(3), estimate_bias=augmented
    )
    estimator = kind(Q, np.array([0.0, 0.0, sign * prior]), np.diag(variances), 0.0, **options)
    sat = g.Satellite(
        g.SatelliteGeometry(5.0, 0.125 * np.eye(3), []),
        g.ADCSSubsystem(sensors=[gyro], estimator=estimator),
    )
    state = g.State(
        g.AttitudeState(Q, np.array([0.2, 0.0, sign * 2.0])),
        g.OrbitalState.from_cartesian(
            np.array([7e6, 0.0, 0.0]), np.array([0.0, 7500.0, 0.0]), 2461000.5
        ),
    )
    result = g.simulate(
        sat,
        g.Environment(),
        g.DynamicsConfig(forces=[], torques=[]),
        state,
        g.CoupledSolver(g.CoupledRK4Propagator(0.05), tf=0.05, progress=False),
        backend=backend,
        seed=29,
        resultsformat=g.ResultsFormat(
            gyroscope_reading=True,
            estimated_rate=True,
            estimated_covariance=True,
            estimated_sensor_biases=augmented,
        ),
    ).satellites["sat_000"]
    assert result.gyroscope_reading is not None and result.gyroscope_reading[0, 2] == sign
    assert result.estimated_covariance is not None
    p = result.estimated_covariance[0].reshape(len(variances), -1)
    return result, p[attitude_dim:, attitude_dim:]


@pytest.mark.parametrize("backend", ["Python", "C", "Rust"])
@pytest.mark.parametrize("kind", FILTERS)
@pytest.mark.parametrize("policy", ["discard", "as_reported", "inflate"])
def test_gyro_uses_unclipped_axes(backend: str, kind: Any, policy: str) -> None:
    options: dict[str, Any] = {}
    if policy != "discard":  # Exercise the constructor default.
        options["saturation_policy"] = policy
    if policy == "inflate":
        options["saturation_inflation"] = 100.0
    result, p = _first(backend, kind, 1, 1.2, **options)
    prior = 0.01
    bias = 0.0025 if len(p) == 6 else 0.0
    gain = prior / (prior + bias + 0.0001)
    np.testing.assert_allclose(
        result.estimated_rate[0, :2], gain * result.gyroscope_reading[0, :2], atol=1e-10
    )
    noise = 0.01 if policy == "inflate" else 0.0001
    k = 0.0 if policy == "discard" else prior / (prior + bias + noise)
    assert result.estimated_rate[0, 2] == pytest.approx(1.2 - k * 0.2, abs=1e-10)
    assert p[2, 2] == pytest.approx(prior * (1 - k), abs=1e-10)


@pytest.mark.parametrize("backend", ["Python", "C", "Rust"])
@pytest.mark.parametrize("kind", FILTERS)
@pytest.mark.parametrize("sign", [-1, 1])
def test_gyro_half_normal(backend: str, kind: Any, sign: int) -> None:
    # The threshold is exactly the predicted mean. Its one-sided conditional
    # mean and variance follow directly from the half-normal distribution.
    result, p = _first(backend, kind, sign, 1.0, saturation_policy="censored")
    rate = 0.01
    bias = 0.0025 if len(p) == 6 else 0.0
    s = rate + bias + 0.0001
    shift = sign * np.sqrt(2.0 / (np.pi * s))
    assert result.estimated_rate[0, 2] == pytest.approx(sign + shift * rate, abs=1e-10)
    assert p[2, 2] == pytest.approx(rate - (shift * rate) ** 2, abs=1e-10)
    if bias:
        assert result.estimated_sensor_biases[0, 2] == pytest.approx(shift * bias, abs=1e-10)
        assert p[5, 5] == pytest.approx(bias - (shift * bias) ** 2, abs=1e-10)
        assert p[2, 5] == pytest.approx(-(shift**2) * rate * bias, abs=1e-10)
