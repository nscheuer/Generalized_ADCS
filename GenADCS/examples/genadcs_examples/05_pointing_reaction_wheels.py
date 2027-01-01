"""05 - Pointing with reaction wheels: MRP feedback + L2 allocation.

What it teaches: three orthogonal reaction wheels and a full pointing
controller -- ``MRPFeedbackLinearized`` feedback, ``Passthrough`` feedforward
and an ``L2Allocator`` -- first tracking nadir, then switching to Sun
pointing at 60 s. Onboard inputs are ideal (truth), so this isolates the
controller and allocator from sensing and estimation.

Builds on: 04_detumble_magnetorquers (a closed loop, now with wheels and a
pointing goal instead of magnetorquers and detumbling) and
03_sensors (here the sensors are bypassed with ideal inputs).

Run from the repository root:
    python GenADCS/examples/genadcs_examples/05_pointing_reaction_wheels.py [C|Rust|Python] [--show] [--save DIR]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
import numpy as np

from GenADCS import (
    DE421,
    ADCSSubsystem,
    AttitudeState,
    CoupledRK4Propagator,
    CoupledSolver,
    DynamicsConfig,
    Earth,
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
from GenADCS.backends.python.hardware import (
    ADCSMode,
    ADCSStateMachine,
    AttitudeController,
    L2Allocator,
    MRPFeedbackLinearized,
    NoDesaturation,
    Passthrough,
)
from GenADCS.backends.python.hardware.ADCS_subsystem.goals import NadirGoal, SunGoal
from GenADCS.backends.shared.plotting import (
    AbsolutePointingErrorPlot,
    BodyAngularRatePlot,
    CommandedWheelTorquePlot,
    plot,
)


def _pointing_error_deg(run) -> float:
    dot = abs(float(run.satellite_attitude[-1] @ run.goal_attitude[-1]))
    return float(np.rad2deg(2.0 * np.arccos(np.clip(dot, 0.0, 1.0))))


def main(backend: str = "C", show: bool = False, save: Path | None = None):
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
    controller = AttitudeController(
        feedback=MRPFeedbackLinearized(kp=0.5, kd=1.4),
        feedforward=Passthrough(),
        allocator=L2Allocator(),
        desaturation=NoDesaturation(),
    )
    adcs = ADCSSubsystem(
        reaction_wheels=wheels,
        N=1,
        state_machine=ADCSStateMachine(
            initial="nadir",
            modes=[
                ADCSMode("nadir", goal=NadirGoal(), controller=controller),
                ADCSMode("sun", goal=SunGoal(), controller=controller),
            ],
            timeline=[(60.0, "sun")],
        ),
    )
    satellite = Satellite(
        geometry=SatelliteGeometry(mass=12.0, inertia=np.diag((0.15, 0.12, 0.08)), panels=[]),
        adcs=adcs,
    )
    environment = Environment(planetary_body=Earth(), ephemeris=DE421())
    q0 = np.array([np.cos(np.pi / 12.0), np.sin(np.pi / 12.0), 0.0, 0.0])  # 30 deg off
    initial = State(
        attitude=AttitudeState(orientation=q0, rates=(0.04, -0.03, 0.02)),
        orbit=OrbitalState.from_cartesian(
            position=(6_878_137.0, 0.0, 0.0),
            velocity=(0.0, 7_612.6, 0.0),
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
        ),
    )

    run = result.satellites["sat_000"]
    print(f"{result.backend}: nadir (0-60 s) then Sun (60-120 s), 3 wheels, ideal inputs")
    print(f"final pointing error: {_pointing_error_deg(run):.3f} deg")
    print(f"final body rate: {np.linalg.norm(run.satellite_rate[-1]):.4f} rad/s")

    fig, _ = plot(
        result,
        AbsolutePointingErrorPlot(option="magnitude", title="Pointing error"),
        BodyAngularRatePlot(title="Body angular rate"),
        CommandedWheelTorquePlot(title="Commanded wheel torque"),
        layout=(3, 1),
        title="05 - MRP + L2: nadir, then Sun",
        show=show,
    )
    if save is not None:
        save.mkdir(parents=True, exist_ok=True)
        fig.savefig(save / "05_pointing_reaction_wheels.png", dpi=150)
        print(f"saved {save / '05_pointing_reaction_wheels.png'}")
    if not show:
        import matplotlib.pyplot as plt

        plt.close(fig)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("backend", nargs="?", default="C", choices=("C", "Rust", "Python"))
    parser.add_argument("--show", action="store_true", help="display the figure interactively")
    parser.add_argument("--save", type=Path, default=None, help="directory for the PNG figure")
    args = parser.parse_args()
    main(backend=args.backend, show=args.show, save=args.save)
