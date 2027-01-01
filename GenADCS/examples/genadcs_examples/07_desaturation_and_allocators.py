"""07 - Desaturation and allocators: a 4-wheel pyramid, L-inf + Hogan-Schaub.

What it teaches: redundancy and momentum management. Four wheels on a
pyramid (three body axes plus a diagonal) are allocated with an
``LInfinityAllocator`` and desaturated by ``HoganSchaubManagement``, which
uses the nullspace of the wheel geometry for redistribution and the
magnetorquers for a true momentum dump. Redistribution removes the nullspace
part of the initial wheel momentum within the first minute. The net momentum
that remains can only leave through the magnetorquers, which takes about half
of the one-orbit run.

Builds on: 05_pointing_reaction_wheels (MRP feedback + allocator, now with
four wheels, a different allocator, and desaturation) and
04_detumble_magnetorquers (magnetorquers now dump wheel momentum).

Run from the repository root:
    python GenADCS/examples/genadcs_examples/07_desaturation_and_allocators.py [C|Rust|Python] [--show] [--save DIR]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
import numpy as np

from GenADCS import (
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
    HoganSchaubManagement,
    LInfinityAllocator,
    MRPFeedbackLinearized,
    Passthrough,
)
from GenADCS.backends.python.hardware.ADCS_subsystem.goals import QuaternionGoal
from GenADCS.backends.python.hardware.ADCS_subsystem.sensors import Magnetometer
from GenADCS.backends.shared.plotting import (
    AbsolutePointingErrorPlot,
    CommandedMagneticDipolePlot,
    CommandedWheelTorquePlot,
    WheelMomentumPlot,
    plot,
)

IDENTITY = np.array([1.0, 0.0, 0.0, 0.0])


def _pointing_error_deg(run) -> float:
    dot = abs(float(run.satellite_attitude[-1] @ run.goal_attitude[-1]))
    return float(np.rad2deg(2.0 * np.arccos(np.clip(dot, 0.0, 1.0))))


def main(backend: str = "C", show: bool = False, save: Path | None = None):
    if not show:
        matplotlib.use("Agg")

    pyramid = np.array([[1.0, 0.0, 1.0], [-1.0, 0.0, 1.0], [0.0, 1.0, 1.0], [0.0, -1.0, 1.0]])
    pyramid /= np.linalg.norm(pyramid, axis=1)[:, None]
    wheels = [
        ReactionWheel(
            position=(0.0, 0.0, 0.0),
            orientation=tuple(axis),
            rotational_inertia=0.005,
            max_torque=0.01,
            max_momentum=0.5,
        )
        for axis in pyramid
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
    controller = AttitudeController(
        feedback=MRPFeedbackLinearized(kp=0.5, kd=1.4),
        feedforward=Passthrough(),
        allocator=LInfinityAllocator(),
        desaturation=HoganSchaubManagement(gain=0.5, target_momentum=0.0, mtq_gain=0.2),
    )
    satellite = Satellite(
        geometry=SatelliteGeometry(mass=12.0, inertia=np.diag((0.15, 0.12, 0.08)), panels=[]),
        adcs=ADCSSubsystem(
            reaction_wheels=wheels,
            magnetorquers=magnetorquers,
            sensors=[magnetometer],
            N=1,
            state_machine=ADCSStateMachine(
                initial="point",
                modes=[
                    ADCSMode(
                        "point",
                        goal=QuaternionGoal((1.0, 0.0, 0.0, 0.0)),
                        controller=controller,
                    )
                ],
            ),
        ),
    )
    environment = Environment(planetary_body=Earth(), magnetic_field=IGRF14())

    # Start with both nullspace and net wheel momentum, plus a 22.5 deg offset.
    nullspace = np.array([0.5, 0.5, -0.5, -0.5])  # no net torque or momentum
    h0 = 0.20 * nullspace + np.array([0.04, -0.03, 0.02, 0.01])
    q0 = np.array([np.cos(np.pi / 16.0), np.sin(np.pi / 16.0), 0.0, 0.0])
    initial = State(
        attitude=AttitudeState(orientation=q0, rates=(0.02, -0.02, 0.01)),
        orbit=OrbitalState.from_cartesian(
            position=(6_878_137.0, 0.0, 0.0),
            velocity=(0.0, 5_382.9, 5_382.9),
            julian_date=2_461_000.5,
        ),
        internal=WheelMomentumState(wheel_momentum=h0),
    )
    solver = CoupledSolver(CoupledRK4Propagator(dt=0.25), tf=5700.0, progress=False)
    result = simulate(
        satellite,
        environment,
        DynamicsConfig(forces=[], torques=[]),
        initial,
        solver,
        backend=backend,
        onboard_inputs=OnboardInputs(
            attitude="ideal", angular_rate="ideal", wheel_momentum="ideal"
        ),
        resultsformat=ResultsFormat(
            N=4,
            satellite_attitude=True,
            goal_attitude=True,
            satellite_wheel_momenta=True,
            commanded_wheel_torque=True,
            commanded_magnetic_dipole=True,
        ),
    )

    run = result.satellites["sat_000"]
    h = run.satellite_wheel_momenta
    print(f"{result.backend}: 4-wheel pyramid, L-inf allocator + Hogan-Schaub desaturation")
    print(f"wheel momentum ||h||: {np.linalg.norm(h[0]):.4f} -> {np.linalg.norm(h[-1]):.4f} N m s")
    print(f"final pointing error: {_pointing_error_deg(run):.3f} deg")

    fig, _ = plot(
        result,
        AbsolutePointingErrorPlot(option="magnitude", title="Pointing error"),
        WheelMomentumPlot(title="Wheel momentum"),
        CommandedWheelTorquePlot(title="Commanded wheel torque"),
        CommandedMagneticDipolePlot(title="Commanded magnetic dipole"),
        layout=(2, 2),
        title="07 - 4-wheel desaturation",
        show=show,
    )
    if save is not None:
        save.mkdir(parents=True, exist_ok=True)
        fig.savefig(save / "07_desaturation_and_allocators.png", dpi=150)
        print(f"saved {save / '07_desaturation_and_allocators.png'}")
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
