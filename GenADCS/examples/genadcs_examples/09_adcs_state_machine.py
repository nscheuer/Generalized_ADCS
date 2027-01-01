"""09 - ADCS state machine: detumble, then nadir, with wheel gating.

What it teaches: an ``ADCSStateMachine`` with a timeline. The spacecraft
detumbles with magnetorquers only (reaction wheels gated off) for 20 s, then
switches to nadir pointing with the wheels gated on and the magnetorquers
gated off. The ADCS alone owns this sequence -- there is no OBC yet.

Builds on: 04_detumble_magnetorquers (the detumble mode) and
05_pointing_reaction_wheels (the pointing mode), now sequenced together.

Run from the repository root:
    python GenADCS/examples/genadcs_examples/09_adcs_state_machine.py [Rust|C|Python] [--show] [--save DIR]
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
    State,
    WheelMomentumState,
    simulate,
)
from GenADCS.backends.python.hardware import (
    ADCSMode,
    ADCSStateMachine,
    AttitudeController,
    BDot,
    L2Allocator,
    MRPFeedbackLinearized,
    Passthrough,
)
from GenADCS.backends.python.hardware.ADCS_subsystem.goals import NadirGoal, NoGoal
from GenADCS.backends.python.hardware.ADCS_subsystem.sensors import Magnetometer
from GenADCS.backends.shared.plotting import (
    AbsolutePointingErrorPlot,
    BodyAngularRatePlot,
    CommandedMagneticDipolePlot,
    CommandedWheelTorquePlot,
    plot,
)

IDENTITY = np.array([1.0, 0.0, 0.0, 0.0])


def _pointing_error_deg(run) -> float:
    dot = abs(float(run.satellite_attitude[-1] @ run.goal_attitude[-1]))
    return float(np.rad2deg(2.0 * np.arccos(np.clip(dot, 0.0, 1.0))))


def main(backend: str = "Rust", show: bool = False, save: Path | None = None):
    if not show:
        matplotlib.use("Agg")

    wheels = [
        ReactionWheel(
            position=(0.0, 0.0, 0.0),
            orientation=axis,
            rotational_inertia=0.005,
            max_torque=0.01,
            max_momentum=0.1,
        )
        for axis in ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))
    ]
    magnetorquers = [
        Magnetorquer(position=(0.0, 0.0, 0.0), orientation=tuple(axis), max_dipole=0.5)
        for axis in np.eye(3)
    ]
    magnetometer = Magnetometer(
        position=np.zeros(3),
        orientation=IDENTITY,
        misalignment=IDENTITY,
        saturation_value=1.0,
        noise=1e-16 * np.eye(3),
        bias=np.zeros(3),
    )
    pointing = AttitudeController(
        feedback=MRPFeedbackLinearized(kp=0.5, kd=1.4),
        feedforward=Passthrough(),
        allocator=L2Allocator(),
    )
    adcs = ADCSSubsystem(
        reaction_wheels=wheels,
        magnetorquers=magnetorquers,
        sensors=[magnetometer],
        N=1,
        state_machine=ADCSStateMachine(
            initial="detumble",
            modes=[
                ADCSMode(
                    "detumble",
                    goal=NoGoal(),
                    controller=BDot(gain=5e5),
                    actuators={"reaction_wheels": False, "magnetorquers": True},
                ),
                ADCSMode(
                    "nadir",
                    goal=NadirGoal(),
                    controller=pointing,
                    actuators={"reaction_wheels": True, "magnetorquers": False},
                ),
            ],
            timeline=[(20.0, "nadir")],
        ),
    )
    satellite = Satellite(
        geometry=SatelliteGeometry(mass=12.0, inertia=np.diag((0.15, 0.12, 0.08)), panels=[]),
        adcs=adcs,
    )
    environment = Environment(planetary_body=Earth(), ephemeris=DE421(), magnetic_field=IGRF14())
    initial = State(
        attitude=AttitudeState(orientation=IDENTITY, rates=(0.06, -0.04, 0.03)),
        orbit=OrbitalState.from_cartesian(
            position=(6_878_137.0, 0.0, 0.0),
            velocity=(0.0, 5_382.9, 5_382.9),
            julian_date=2_461_000.5,
        ),
        internal=WheelMomentumState(wheel_momentum=np.zeros(3)),
    )
    solver = CoupledSolver(CoupledRK4Propagator(dt=0.25), tf=120.0, progress=False)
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
            N=4,
            satellite_attitude=True,
            satellite_rate=True,
            goal_attitude=True,
            commanded_wheel_torque=True,
            commanded_magnetic_dipole=True,
        ),
    )

    run = result.satellites["sat_000"]
    rates = np.linalg.norm(run.satellite_rate, axis=1)
    print(f"{result.backend}: detumble (0-20 s, wheels off) -> nadir (wheels on)")
    print(f"body rate: {rates[0]:.4f} -> {rates[-1]:.4f} rad/s")
    print(f"final pointing error: {_pointing_error_deg(run):.3f} deg")

    fig, _ = plot(
        result,
        AbsolutePointingErrorPlot(option="magnitude", title="Pointing error"),
        BodyAngularRatePlot(title="Body angular rate"),
        CommandedWheelTorquePlot(title="Commanded wheel torque"),
        CommandedMagneticDipolePlot(title="Commanded magnetic dipole"),
        layout=(2, 2),
        title="09 - ADCS timeline: detumble -> nadir",
        show=show,
    )
    if save is not None:
        save.mkdir(parents=True, exist_ok=True)
        fig.savefig(save / "09_adcs_state_machine.png", dpi=150)
        print(f"saved {save / '09_adcs_state_machine.png'}")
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
