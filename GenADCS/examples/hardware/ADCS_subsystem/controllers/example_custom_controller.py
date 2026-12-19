"""Run an ordinary Python controller every 0.1 s inside a compiled RK4 simulation."""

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
    OnboardInputs,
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
    # This ordinary Python callback can call your own library or keep a log.
    # Only the callback runs in Python. Leave NUMBA_DISABLE_JIT unset.
    tick_times = []

    def record_and_damp(inputs, state, wheel_torque, magnetic_dipole):
        tick_times.append(inputs.time_s)
        damp_spin(inputs, state, wheel_torque, magnetic_dipole)

    controller = CustomController.from_python(record_and_damp, params=(0.05,))
    # For a fully compiled law without the Python log, use this instead.
    # controller = CustomController(damp_spin, params=(0.05,))

    wheel = ReactionWheel(
        position=(0.0, 0.0, 0.0),
        orientation=(0.0, 0.0, 1.0),
        rotational_inertia=0.001,
        max_torque=0.01,
        max_momentum=0.02,
    )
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
        onboard_inputs=OnboardInputs(
            attitude="ideal", angular_rate="ideal", wheel_momentum="ideal"
        ),
    )
    run = result.satellites["sat_000"]
    rate = run.satellite_rate[:, 2]
    if tick_times:
        print(
            f"Python calls = {len(tick_times)} from {tick_times[0]:.1f} to {tick_times[-1]:.1f} s"
        )
    print(f"Initial wheel command = {run.commanded_wheel_torque[0, 0]:.4f} N m")
    print(f"Body z rate = {rate[0]:.4f} -> {rate[-1]:.4f} rad/s")


if __name__ == "__main__":
    main()
