"""Two gyros with a common rate prior and independent measurement errors."""

import numpy as np
import pytest

from GenADCS import (
    ADCSSubsystem,
    DynamicsConfig,
    Environment,
    ResultsFormat,
    Satellite,
    SatelliteGeometry,
    simulate,
)
from GenADCS.backends.python.hardware.ADCS_subsystem.sensors import Gyroscope
from GenADCS.tests.conformance.hardware.ADCS_subsystem.estimators.plain_ukf_simulate_scenarios import (
    BACKENDS,
    FILTERS,
    IDENTITY,
    _solver,
    _state,
)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("kind", FILTERS)
def test_two_gyros_have_conditional_or_joint_innovation(
    backend: str, kind: str
) -> None:
    """Independent information form for the posterior and conditional NIS."""
    prior, first, second = 1e-4, 1e-6, 4e-6
    gyros = [
        Gyroscope(np.zeros(3), IDENTITY, IDENTITY, 1.0, v * np.eye(3), np.zeros(3))
        for v in (first, second)
    ]
    estimator = FILTERS[kind](
        IDENTITY,
        np.zeros(3),
        np.diag([1e-3] * 3 + [prior] * 3),
        0.0,
        alpha=0.75,
        kappa=1.0,
    )
    sat = Satellite(
        SatelliteGeometry(10.0, np.eye(3), []),
        ADCSSubsystem(sensors=gyros, estimator=estimator),
    )
    result = simulate(
        sat,
        Environment(),
        DynamicsConfig(),
        _state(np.array([0.01, -0.02, 0.03])),
        _solver("rk4", 0.25, 0.0),
        backend=backend,
        seed=101,
        resultsformat=ResultsFormat(
            gyroscope_reading=True,
            estimated_rate=True,
            estimated_covariance=True,
            normalized_innovation_squared=True,
        ),
    )
    fields = result.satellites["sat_000"].fields
    a, b = fields["gyroscope_reading"][0].reshape(2, 3)
    variance = 1 / (1 / prior + 1 / first + 1 / second)
    rate = variance * (a / first + b / second)
    np.testing.assert_allclose(fields["estimated_rate"][0], rate, rtol=0, atol=1e-13)
    covariance = fields["estimated_covariance"][0].reshape(6, 6)
    np.testing.assert_allclose(
        covariance[3:, 3:], variance * np.eye(3), rtol=0, atol=1e-16
    )

    # Factor the joint likelihood into the first observation and the
    # conditional likelihood of the second. Both have three components.
    posterior_one = 1 / (1 / prior + 1 / first)
    residual = b - posterior_one * a / first
    nis = residual @ residual / (second + posterior_one)
    if kind == "batched_ukf":
        nis += a @ a / (first + prior)
    np.testing.assert_allclose(
        fields["normalized_innovation_squared"][0, 0], nis, rtol=1e-11, atol=1e-12
    )
