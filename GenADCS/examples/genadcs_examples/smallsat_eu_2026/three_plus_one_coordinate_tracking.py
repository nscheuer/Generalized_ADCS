"""SmallSat EU 2026 example: 3+1 Coordinate Tracking (GenADCS 3.0, Rust backend)."""

import numpy as np

from GenADCS import (
    ADCSSubsystem,
    AttitudeState,
    CoupledRK4Propagator,
    CoupledSolver,
    DE421,
    DynamicsConfig,
    Earth,
    Environment,
    IGRF14,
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


def make_3u_panels() -> list[SatellitePanel]:
    """Build the six outer faces of a 10 x 10 x 30 cm 3U CubeSat (long axis +Z)."""
    return [
        SatellitePanel(position=(0.05, 0.0, 0.0), orientation=(0.0, np.pi / 2, 0.0), dimensions=(0.3, 0.1)),
        SatellitePanel(position=(-0.05, 0.0, 0.0), orientation=(0.0, -np.pi / 2, 0.0), dimensions=(0.3, 0.1)),
        SatellitePanel(position=(0.0, 0.05, 0.0), orientation=(-np.pi / 2, 0.0, 0.0), dimensions=(0.1, 0.3)),
        SatellitePanel(position=(0.0, -0.05, 0.0), orientation=(np.pi / 2, 0.0, 0.0), dimensions=(0.1, 0.3)),
        SatellitePanel(position=(0.0, 0.0, 0.15), orientation=(0.0, 0.0, 0.0), dimensions=(0.1, 0.1)),
        SatellitePanel(position=(0.0, 0.0, -0.15), orientation=(np.pi, 0.0, 0.0), dimensions=(0.1, 0.1)),
    ]


def main() -> None:
    magnetorquers = [
        Magnetorquer(position=(0.0, 0.0, 0.0), orientation=tuple(axis), max_dipole=0.2)
        for axis in np.eye(3)
    ]
    reaction_wheels = [
        ReactionWheel(
            position=(0.0, 0.0, 0.0),
            orientation=(0.0, 0.0, 1.0),
            max_torque=0.23e-3,
            rotational_inertia=5.7e-6,
            max_momentum=3.5e-3,
        )
    ]
    magnetometer = Magnetometer(
        position=np.zeros(3),
        orientation=np.array([1.0, 0.0, 0.0, 0.0]),
        misalignment=np.array([1.0, 0.0, 0.0, 0.0]),
        saturation_value=1.0,
        noise=1e-18 * np.eye(3),
        bias=np.zeros(3),
    )

    controller = AttitudeController(
        feedback=MRPFeedbackLinearized(kp=5e-5, kd=2e-3),
        feedforward=Passthrough(),
        allocator=LPAllocator(),
    )
    goal = CoordinateGoal(lat=42.36, lon=-71.06, boresight=(0.0, 0.0, 1.0))

    geometry = SatelliteGeometry(
        mass=4.0,
        inertia=np.diag((0.03, 0.03, 0.01)),
        panels=make_3u_panels(),
    )
    adcs = ADCSSubsystem(
        sensors=[magnetometer],
        reaction_wheels=reaction_wheels,
        magnetorquers=magnetorquers,
        N=1,
        state_machine=ADCSStateMachine(
            initial="track_boston",
            modes=[ADCSMode("track_boston", goal=goal, controller=controller)],
        ),
    )
    satellite = Satellite(geometry=geometry, adcs=adcs)

    environment = Environment(
        planetary_body=Earth(),
        ephemeris=DE421(),
        magnetic_field=IGRF14(),
    )
    initial = State(
        attitude=AttitudeState(
            orientation=(1.0, 0.0, 0.0, 0.0),
            rates=(0.01, -0.02, 0.01),
        ),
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
        backend="Rust",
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

    plot(
        result,
        AbsolutePointingErrorPlot(option="magnitude", title="Target pointing error"),
        BodyAngularRatePlot(title="Body angular velocity"),
        CommandedWheelTorquePlot(title="Commanded RW torque", labels=("z-wheel",)),
        CommandedMagneticDipolePlot(title="Commanded MTQ dipole", labels=("x", "y", "z")),
        layout=(2, 2),
        title="3+1 Coordinate Tracking — Boston (42.36°N, 71.06°W) · Rust backend",
        figure_kwargs={"figsize": (11, 6.8)},
        show=True,
    )


if __name__ == "__main__":
    main()
