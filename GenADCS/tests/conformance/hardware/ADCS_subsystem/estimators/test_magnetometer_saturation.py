"""A saturated magnetometer axis returns to range while its prediction is still high."""

from math import erfc, exp, pi, sqrt
from typing import Any

import numpy as np
import pytest

import GenADCS as g
from GenADCS.tests.conformance.hardware.ADCS_subsystem.estimators.plain_ukf_simulate_scenarios import (
    BACKENDS,
    EPOCH_UTC_JD,
    IDENTITY,
    POSITION_M,
    VELOCITY_M_S,
)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize(
    "filter_cls", (g.AugmentedAttitudeMEKF, g.AugmentedAttitudeUKF, g.AugmentedAttitudeSRUKF)
)
@pytest.mark.parametrize("policy", ("discard", "censored", "inflate"))
def test_magnetic_bias_at_limit_and_back_in_range(
    backend: str, filter_cls: Any, policy: str
) -> None:
    """Check two scalar bias updates with negligible attitude uncertainty."""
    sensor = g.Magnetometer(
        np.zeros(3),
        IDENTITY,
        IDENTITY,
        50e-6,
        1e-12 * np.eye(3),
        np.array([53.8e-6, 0.0, 0.0]),
        estimate_bias=True,
    )
    estimator = filter_cls(
        IDENTITY,
        np.zeros(3),
        np.diag([1e-16] * 6 + [1e-12] * 3),
        0.0,
        initial_sensor_bias=np.array([56.5e-6, 0.0, 0.0]),
        saturation_policy=policy,
        saturation_inflation=4.0 if policy == "inflate" else None,
    )
    satellite = g.Satellite(
        g.SatelliteGeometry(4.0, np.eye(3)),
        g.ADCSSubsystem(sensors=[sensor], estimator=estimator),
    )
    run = (
        g.simulate(
            satellite,
            g.Environment(magnetic_field=g.IGRF14()),
            g.DynamicsConfig(forces=[], torques=[]),
            g.State(
                g.AttitudeState(IDENTITY, np.zeros(3)),
                g.OrbitalState.from_cartesian(POSITION_M, VELOCITY_M_S, EPOCH_UTC_JD),
            ),
            g.CoupledSolver(g.CoupledRK4Propagator(0.25), tf=0.25, progress=False),
            backend=backend,
            onboard_inputs=g.OnboardInputs(orbit="ideal"),
            seed=3,
            resultsformat=g.ResultsFormat(
                magnetometer_reading=True,
                magnetic_field=True,
                estimated_sensor_biases=True,
                estimated_covariance=True,
                measurement_innovation=True,
                measurement_residual=True,
            ),
        )
        .satellites["sat_000"]
        .fields
    )

    # In microtesla the prior and sensor each have unit variance.
    field = run["magnetic_field"][:, 0] * 1e6
    reading = run["magnetometer_reading"][:, 0] * 1e6
    assert reading[0] == 50.0 and abs(reading[1]) < 50.0
    bias, variance = 56.5, 1.0
    delta = 50.0 - (field[0] + bias)
    if policy == "censored":
        # Condition the bias on the noisy signal exceeding the positive rail.
        a = delta / sqrt(2.0)
        ratio = sqrt(2.0 / pi) * exp(-0.5 * a**2) / erfc(a / sqrt(2.0))
        bias += ratio / sqrt(2.0)
        variance -= 0.5 * ratio * (ratio - a)
    elif policy == "inflate":
        bias += delta / 5.0
        variance = 4.0 / 5.0
    else:
        assert np.isnan(run["measurement_innovation"][0, 0])
    covariance = run["estimated_covariance"].reshape(-1, 9, 9) * 1e12
    np.testing.assert_allclose(covariance[0, 6:, 6:], np.diag([variance, 0.5, 0.5]), atol=1e-8)

    # Both the predicted and corrected signals exceed the limit on the second tick.
    innovation = reading[1] - (field[1] + bias)
    gain = variance / (variance + 1.0)
    corrected = bias + gain * innovation
    assert field[1] + corrected > 50.0
    np.testing.assert_allclose(run["estimated_sensor_biases"][:, 0] * 1e6, [bias, corrected])
    assert covariance[1, 6, 6] == pytest.approx(variance * (1.0 - gain), abs=1e-8)
    assert run["measurement_innovation"][1, 0] * 1e6 == pytest.approx(innovation, abs=1e-8)
    assert run["measurement_residual"][1, 0] * 1e6 == pytest.approx(
        innovation * (1.0 - gain), abs=1e-8
    )
