"""06 - Coordinate tracking: 3 magnetorquers + 1 wheel, one ground target.

What it teaches: a ``CoordinateGoal`` (latitude/longitude, body +Z toward the
target) tracked by an ``AttitudeController`` with an LP allocator, using a
3+1 actuator set -- three magnetorquers and a single Z reaction wheel. The
LP allocator decides per step how much of the commanded torque each actuator
supplies, so this is a constrained-allocation problem, not a 3-axis wheel
problem like 05.

Builds on: 05_pointing_reaction_wheels (MRP feedback + allocator, now LP and
with a moving geographic goal) and 04_detumble_magnetorquers (magnetorquers
return, now alongside a wheel).

Run from the repository root:
    python GenADCS/examples/genadcs_examples/06_coordinate_tracking.py [Rust|C|Python] [--show] [--save DIR]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
import numpy as np

from GenADCS import (
    DE421,
    IGRF14,
    ADCSSubsystem,
    AttitudeState,
    CoupledRK4Propagator,
    CoupledSolver,
    DynamicsConfig,
    Earth,
    Environment,
    Magnetorquer,
    OnboardInputs,
    OrbitalState,
    ReactionWheel,
    ResultsFormat,
    Satellite,
    SatelliteGeometry,
    SatellitePanel,
    State,
    WheelMomentumState,
    simulate,
)
from GenADCS.backends.python.hardware import (
    ADCSMode,
    ADCSStateMachine,
    AttitudeController,
    MRPFeedbackLinearized,
    Passthrough,
)
from GenADCS.backends.python.hardware.ADCS_subsystem.controllers.allocator import LPAllocator
from GenADCS.backends.python.hardware.ADCS_subsystem.goals import CoordinateGoal
from GenADCS.backends.python.hardware.ADCS_subsystem.sensors import Magnetometer
from GenADCS.backends.shared.plotting import (
    AbsolutePointingErrorPlot,
    BodyAngularRatePlot,
    CommandedMagneticDipolePlot,
    CommandedWheelTorquePlot,
    plot,
)

IDENTITY = np.array([1.0, 0.0, 0.0, 0.0])


def make_3u_panels() -> list[SatellitePanel]:
    """The six outer faces of a 10 x 10 x 30 cm 3U CubeSat (long axis +Z)."""
    return [
        SatellitePanel(
            position=(0.05, 0.0, 0.0), orientation=(0.0, np.pi / 2, 0.0), dimensions=(0.3, 0.1)
        ),
        SatellitePanel(
            position=(-0.05, 0.0, 0.0), orientation=(0.0, -np.pi / 2, 0.0), dimensions=(0.3, 0.1)
        ),
        SatellitePanel(
            position=(0.0, 0.05, 0.0), orientation=(-np.pi / 2, 0.0, 0.0), dimensions=(0.1, 0.3)
        ),
        SatellitePanel(
            position=(0.0, -0.05, 0.0), orientation=(np.pi / 2, 0.0, 0.0), dimensions=(0.1, 0.3)
        ),
        SatellitePanel(
            position=(0.0, 0.0, 0.15), orientation=(0.0, 0.0, 0.0), dimensions=(0.1, 0.1)
        ),
        SatellitePanel(
            position=(0.0, 0.0, -0.15), orientation=(np.pi, 0.0, 0.0), dimensions=(0.1, 0.1)
        ),
    ]


def _pointing_error_deg(run) -> float:
    dot = abs(float(run.satellite_attitude[-1] @ run.goal_attitude[-1]))
    return float(np.rad2deg(2.0 * np.arccos(np.clip(dot, 0.0, 1.0))))


def main(backend: str = "Rust", show: bool = False, save: Path | None = None):
    if not show:
        matplotlib.use("Agg")

    magnetorquers = [
        Magnetorquer(position=(0.0, 0.0, 0.0), orientation=tuple(axis), max_dipole=0.2)
        for axis in np.eye(3)
    ]
    reaction_wheels = [
        ReactionWheel(
            position=(0.0, 0.0, 0.0),
            orientation=(0.0, 0.0, 1.0),
            rotational_inertia=5.7e-6,
            max_torque=0.23e-3,
            max_momentum=3.5e-3,
        )
    ]
    magnetometer = Magnetometer(
        position=np.zeros(3),
        orientation=IDENTITY,
        misalignment=IDENTITY,
        saturation_value=1.0,
        noise=1e-18 * np.eye(3),
        bias=np.zeros(3),
    )
    controller = AttitudeController(
        feedback=MRPFeedbackLinearized(kp=5e-4, kd=2e-2),
        feedforward=Passthrough(),
        allocator=LPAllocator(),
    )
    goal = CoordinateGoal(lat=42.36, lon=-71.06, boresight=(0.0, 0.0, 1.0))
    satellite = Satellite(
        geometry=SatelliteGeometry(
            mass=4.0, inertia=np.diag((0.03, 0.03, 0.01)), panels=make_3u_panels()
        ),
        adcs=ADCSSubsystem(
            sensors=[magnetometer],
            reaction_wheels=reaction_wheels,
            magnetorquers=magnetorquers,
            N=1,
            state_machine=ADCSStateMachine(
                initial="track_boston",
                modes=[ADCSMode("track_boston", goal=goal, controller=controller)],
            ),
        ),
    )
    environment = Environment(planetary_body=Earth(), ephemeris=DE421(), magnetic_field=IGRF14())
    initial = State(
        attitude=AttitudeState(orientation=(1.0, 0.0, 0.0, 0.0), rates=(0.01, -0.02, 0.01)),
        orbit=OrbitalState.from_cartesian(
            position=(5_000_000.0, 0.0, 5_000_000.0),
            velocity=(0.0, 7_500.0, 0.0),
            julian_date=2_451_545.22,
        ),
        internal=WheelMomentumState(wheel_momentum=np.zeros(1)),
    )
    solver = CoupledSolver(CoupledRK4Propagator(dt=1.0), tf=500.0, progress=False)
    result = simulate(
        satellite,
        environment,
        DynamicsConfig(forces=[], torques=[]),
        initial,
        solver,
        backend=backend,
        onboard_inputs=OnboardInputs(
            attitude="ideal", angular_rate="ideal", orbit="ideal", wheel_momentum="ideal"
        ),
        resultsformat=ResultsFormat(
            N=1,
            satellite_position=True,
            satellite_velocity=True,
            goal_attitude=True,
            commanded_wheel_torque=True,
            commanded_magnetic_dipole=True,
        ),
    )

    run = result.satellites["sat_000"]
    print(f"{result.backend}: 3+1 coordinate tracking (42.36, -71.06), {len(run.times_s)} samples")
    print(f"final pointing error: {_pointing_error_deg(run):.3f} deg")
    print(f"final wheel momentum: {run.satellite_wheel_momenta[-1]} N m s")

    fig, _ = plot(
        result,
        AbsolutePointingErrorPlot(option="magnitude", title="Target pointing error"),
        BodyAngularRatePlot(title="Body angular velocity"),
        CommandedWheelTorquePlot(title="Commanded RW torque", labels=("z-wheel",)),
        CommandedMagneticDipolePlot(title="Commanded MTQ dipole", labels=("x", "y", "z")),
        layout=(2, 2),
        title="06 - 3+1 Coordinate Tracking",
        figure_kwargs={"figsize": (11, 6.8)},
        show=show,
    )
    if save is not None:
        save.mkdir(parents=True, exist_ok=True)
        fig.savefig(save / "06_coordinate_tracking.png", dpi=150)
        print(f"saved {save / '06_coordinate_tracking.png'}")
    if not show:
        import matplotlib.pyplot as plt

        plt.close(fig)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("backend", nargs="?", default="Rust", choices=("Rust", "C", "Python"))
    parser.add_argument("--show", action="store_true", help="display the figure interactively")
    parser.add_argument("--save", type=Path, default=None, help="directory for the PNG figure")
    args = parser.parse_args()
    main(backend=args.backend, show=args.show, save=args.save)
