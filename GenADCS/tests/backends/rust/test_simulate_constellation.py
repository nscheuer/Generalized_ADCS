"""Rust constellation sensor ticks, including wheel-speed-only satellites."""

import numpy as np

import GenADCS as g
from GenADCS.backends.rust.simulate_constellation import (
    _sensor_every,  # pyright: ignore[reportPrivateUsage, reportUnknownVariableType]
)
from GenADCS.backends.shared.onboard_inputs import flight_view


def _satellite() -> g.Satellite:
    wheel = g.ReactionWheel(
        (0, 0, 0), (0, 0, 1), 0.125, 0.25, 0.5, speed_sensor=g.WheelSpeedSensor()
    )
    return g.Satellite(
        g.SatelliteGeometry(2.0, np.eye(3), []),
        g.ADCSSubsystem(reaction_wheels=[wheel], N=3),
    )


def test_sensor_every_zero_without_any_consumer() -> None:
    satellite = _satellite()
    assert _sensor_every(satellite) == 0


def test_sensor_every_for_measured_wheel_speed_only() -> None:
    # No sensors, estimator, controller or state machine: the flight view's
    # _wheel_speed_config alone must keep the sensor clock running, as in
    # the single-satellite Rust entry and the Python constellation.
    satellite = _satellite()
    flight = flight_view(satellite, g.OnboardInputs(wheel_momentum="measured"))
    assert _sensor_every(flight) == 3


def test_sensor_every_unchanged_for_ideal_wheel_momentum() -> None:
    satellite = _satellite()
    flight = flight_view(satellite, g.OnboardInputs(wheel_momentum="ideal"))
    assert _sensor_every(flight) == 0
