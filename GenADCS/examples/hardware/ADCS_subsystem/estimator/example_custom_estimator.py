"""Estimate a steady z spin from one gyro using a regular Python callback.

This example assumes a known initial attitude, rotation only about body +z
and independent, unbiased gyro noise. A gyro alone cannot correct an unknown
initial orientation or distinguish an unknown bias from a constant spin.
"""

import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[5]))

from GenADCS import (
    ADCSSubsystem,
    AttitudeState,
    CoupledRK4Propagator,
    CoupledSolver,
    CustomEstimator,
    DynamicsConfig,
    Environment,
    OrbitalState,
    ResultsFormat,
    Satellite,
    SatelliteGeometry,
    State,
    simulate,
)
from GenADCS.backends.python.hardware.ADCS_subsystem.sensors import Gyroscope

DT = 0.05
GYRO_VARIANCE = 0.01**2  # (rad/s)^2 per sample
IDENTITY = np.array([1.0, 0.0, 0.0, 0.0])


def estimate_spin(inputs, state, attitude, rate, covariance):
    # Sensor 0 is a body-aligned gyro. Keep a running mean of valid z readings.
    measured = inputs.readings[inputs.sensor_offsets[0] + 2]
    if math.isfinite(measured):
        state[0] += 1.0
        rate[2] += (measured - rate[2]) / state[0]

    # Apply the latest constant-rate estimate over the whole elapsed interval.
    # GenADCS uses scalar-first quaternions mapping inertial to body axes.
    t = inputs.time_s
    half_angle = -0.5 * rate[2] * t
    attitude[0] = math.cos(half_angle)
    attitude[3] = math.sin(half_angle)

    # Only z spin is uncertain. Its angle error is -t times the rate error.
    if state[0] > 0.0:
        covariance[5, 5] = inputs.params[0] / state[0]
    covariance[2, 2] = t * t * covariance[5, 5]
    covariance[2, 5] = covariance[5, 2] = -t * covariance[5, 5]


def initial_estimate():
    return {
        "quaternion": IDENTITY.copy(),
        "rate": np.zeros(3),
        "covariance": np.diag([0.0, 0.0, 0.0, 0.0, 0.0, 1.0]),
        "params": (GYRO_VARIANCE,),
        "state_size": 1,
    }


def scenario(estimator, n=2, seconds=8):
    gyro = Gyroscope(
        np.zeros(3), IDENTITY, IDENTITY, 1.0, GYRO_VARIANCE * np.eye(3), np.zeros(3)
    )
    adcs = ADCSSubsystem(sensors=[gyro], estimator=estimator, N=n)
    return {
        "satellite": Satellite(SatelliteGeometry(10.0, 0.1 * np.eye(3)), adcs),
        "environment": Environment(),
        "dynamics": DynamicsConfig(),
        "state": State(
            AttitudeState(IDENTITY, (0.0, 0.0, 0.1)),
            OrbitalState.from_cartesian(
                (6_878_137.0, 0.0, 0.0), (0.0, 7_612.6, 0.0), 2_461_000.5
            ),
        ),
        "solver": CoupledSolver(
            CoupledRK4Propagator(dt=DT), tf=float(seconds), progress=False
        ),
        "resultsformat": ResultsFormat(
            gyroscope_reading=True,
            estimated_attitude=True,
            estimated_rate=True,
            estimated_covariance=True,
        ),
        "backend": "Python",
        "seed": 7,
    }


def main():
    tick_times = []

    def record_and_update(inputs, state, attitude, rate, covariance):
        tick_times.append(inputs.time_s)
        estimate_spin(inputs, state, attitude, rate, covariance)

    estimator = CustomEstimator.from_python(record_and_update, **initial_estimate())
    # To compile the update too, omit the Python log and use this line instead.
    # estimator = CustomEstimator(estimate_spin, **initial_estimate())
    run = simulate(**scenario(estimator)).satellites["sat_000"]
    if tick_times:
        print(
            f"Python updates = {len(tick_times)} from {tick_times[0]:.1f} to {tick_times[-1]:.1f} s"
        )
    print(f"Estimated z rate = {run.estimated_rate[-1, 2]:.5f} rad/s")
    print(f"Simulated z rate = {run.satellite_rate[-1, 2]:.5f} rad/s")


if __name__ == "__main__":
    main()
