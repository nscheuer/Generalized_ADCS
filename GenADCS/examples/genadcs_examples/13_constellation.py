"""13 - Constellation: three identical satellites, three orbit planes.

What it teaches: ``simulate_constellation`` propagating several satellites
in one call. The satellites are homogeneous -- same geometry, wheels and
Sun-pointing controller -- but each starts in a different orbit plane
(equatorial, 45 deg, near-polar) from a common epoch. One dynamics
configuration is broadcast to all three.

Builds on: 05_pointing_reaction_wheels (the Sun-pointing satellite it
replicates) and 02_orbit_and_environment (three distinct planes).

Run from the repository root:
    python GenADCS/examples/genadcs_examples/13_constellation.py [C|Rust|Python] [--show] [--save DIR]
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
    OnboardInputs,
    OrbitalState,
    ReactionWheel,
    ResultsFormat,
    Satellite,
    SatelliteGeometry,
    State,
    WheelMomentumState,
    simulate_constellation,
)
from GenADCS.backends.python.hardware import (
    ADCSMode,
    ADCSStateMachine,
    AttitudeController,
    L2Allocator,
    MRPFeedbackLinearized,
    Passthrough,
)
from GenADCS.backends.python.hardware.ADCS_subsystem.goals import SunGoal
from GenADCS.backends.shared.plotting import (
    AbsolutePointingErrorPlot,
    BodyAngularRatePlot,
    plot,
)

IDENTITY = np.array([1.0, 0.0, 0.0, 0.0])
AXES = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))
EPOCH_JD = 2_461_000.5


def make_satellite() -> Satellite:
    """One homogeneous member: 10 kg, three wheels, Sun pointing."""
    wheels = [
        ReactionWheel(
            position=(0.0, 0.0, 0.0),
            orientation=axis,
            rotational_inertia=0.005,
            max_torque=0.005,
            max_momentum=0.03,
        )
        for axis in AXES
    ]
    controller = AttitudeController(
        feedback=MRPFeedbackLinearized(kp=0.03, kd=0.25),
        feedforward=Passthrough(),
        allocator=L2Allocator(),
    )
    return Satellite(
        geometry=SatelliteGeometry(mass=10.0, inertia=np.diag((0.12, 0.10, 0.06)), panels=[]),
        adcs=ADCSSubsystem(
            reaction_wheels=wheels,
            N=1,
            state_machine=ADCSStateMachine(
                initial="sun",
                modes=[ADCSMode("sun", goal=SunGoal(), controller=controller)],
            ),
        ),
    )


def _pointing_error_deg(run) -> float:
    dot = abs(float(run.satellite_attitude[-1] @ run.goal_attitude[-1]))
    return float(np.rad2deg(2.0 * np.arccos(np.clip(dot, 0.0, 1.0))))


def main(backend: str = "C", show: bool = False, save: Path | None = None):
    if not show:
        matplotlib.use("Agg")

    satellites = [make_satellite() for _ in range(3)]
    environment = Environment(planetary_body=Earth(), ephemeris=DE421(), magnetic_field=IGRF14())
    dynamics = DynamicsConfig(forces=[], torques=[])  # broadcast to all three
    states = [
        State(  # equatorial, 500 km
            attitude=AttitudeState(orientation=IDENTITY, rates=(0.0, 0.0, 0.0)),
            orbit=OrbitalState.from_cartesian(
                position=(6_878_137.0, 0.0, 0.0),
                velocity=(0.0, 7_612.6, 0.0),
                julian_date=EPOCH_JD,
            ),
            internal=WheelMomentumState(wheel_momentum=np.zeros(3)),
        ),
        State(  # 45 deg inclination, 500 km
            attitude=AttitudeState(orientation=IDENTITY, rates=(0.0, 0.0, 0.0)),
            orbit=OrbitalState.from_cartesian(
                position=(6_878_137.0, 0.0, 0.0),
                velocity=(0.0, 5_382.9, 5_382.9),
                julian_date=EPOCH_JD,
            ),
            internal=WheelMomentumState(wheel_momentum=np.zeros(3)),
        ),
        State(  # near-polar, 600 km
            attitude=AttitudeState(orientation=IDENTITY, rates=(0.0, 0.0, 0.0)),
            orbit=OrbitalState.from_cartesian(
                position=(0.0, 6_978_137.0, 0.0),
                velocity=(-1_005.0, 0.0, 7_492.0),
                julian_date=EPOCH_JD,
            ),
            internal=WheelMomentumState(wheel_momentum=np.zeros(3)),
        ),
    ]
    solver = CoupledSolver(CoupledRK4Propagator(dt=0.5), tf=600.0, progress=False)
    result = simulate_constellation(
        satellites,
        environment,
        dynamics,
        states,
        solver,
        backend=backend,
        seed=42,
        onboard_inputs=OnboardInputs(
            attitude="ideal", angular_rate="ideal", orbit="ideal", wheel_momentum="ideal"
        ),
        resultsformat=ResultsFormat(
            N=4, satellite_attitude=True, satellite_rate=True, goal_attitude=True
        ),
    )

    print(
        f"{result.backend}: {len(result.satellites)} satellites, {len(result.satellites['sat_000'].times_s)} samples each"
    )
    for sat_id, plane in (
        ("sat_000", "equatorial"),
        ("sat_001", "45 deg"),
        ("sat_002", "near-polar"),
    ):
        run = result.satellites[sat_id]
        print(f"  {sat_id} ({plane}): final Sun pointing error {_pointing_error_deg(run):.3f} deg")

    fig, _ = plot(
        result,
        AbsolutePointingErrorPlot(
            option="magnitude", satellite="sat_000", title="sat_000 pointing error"
        ),
        AbsolutePointingErrorPlot(
            option="magnitude", satellite="sat_001", title="sat_001 pointing error"
        ),
        AbsolutePointingErrorPlot(
            option="magnitude", satellite="sat_002", title="sat_002 pointing error"
        ),
        BodyAngularRatePlot(satellite="sat_000", title="sat_000 body rate"),
        layout=(2, 2),
        title="13 - Homogeneous 3-satellite constellation",
        show=show,
    )
    if save is not None:
        save.mkdir(parents=True, exist_ok=True)
        fig.savefig(save / "13_constellation.png", dpi=150)
        print(f"saved {save / '13_constellation.png'}")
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
