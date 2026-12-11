"""Damp spin about the body z axis with one reaction wheel and a custom law."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[5]))

from GenADCS import (
    ADCSSubsystem,
    AttitudeState,
    CoupledRK4Propagator,
    CoupledSolver,
    CustomController,
    DynamicsConfig,
    Environment,
    OrbitalState,
    ReactionWheel,
    ResultsFormat,
    Satellite,
    SatelliteGeometry,
    State,
    WheelMomentumState,
    simulate,
)


def damp_spin(inputs, state, wheel_torque, magnetic_dipole):
    # Positive wheel commands apply positive body torque along the wheel axis.
    wheel_torque[0] = -inputs.params[0] * inputs.rate[2]


def main():
    wheel = ReactionWheel(
        position=(0.0, 0.0, 0.0),
        orientation=(0.0, 0.0, 1.0),
        rotational_inertia=0.001,
        max_torque=0.01,
        max_momentum=0.02,
    )
    controller = CustomController(damp_spin, params=(0.05,))
    satellite = Satellite(
        SatelliteGeometry(mass=10.0, inertia=0.1 * np.eye(3)),
        ADCSSubsystem(reaction_wheels=[wheel], controller=controller, N=2),
    )
    initial = State(
        attitude=AttitudeState((1.0, 0.0, 0.0, 0.0), (0.0, 0.0, 0.1)),
        orbit=OrbitalState.from_cartesian(
            (6_878_137.0, 0.0, 0.0), (0.0, 7_612.6, 0.0), 2_461_000.5
        ),
        internal=WheelMomentumState(wheel_momentum=np.zeros(1)),
    )
    result = simulate(
        satellite,
        Environment(),
        DynamicsConfig(),
        initial,
        CoupledSolver(CoupledRK4Propagator(dt=0.05), tf=8.0, progress=False),
        backend="Python",
        resultsformat=ResultsFormat(commanded_wheel_torque=True),
    )
    run = result.satellites["sat_000"]
    rate = run.satellite_rate[:, 2]
    print(f"Initial wheel command = {run.commanded_wheel_torque[0, 0]:.4f} N m")
    print(f"Body z rate = {rate[0]:.4f} -> {rate[-1]:.4f} rad/s")


if __name__ == "__main__":
    main()
