"""04 - Detumbling with magnetorquers: the B-dot controller.

What it teaches: the first actuator and the first controller. Three
magnetorquers and a magnetometer, a single ``detumble`` ADCS mode running
``BDot``, and no reaction wheels, estimator or pointing goal -- the B-dot law
damps the body rate by driving the magnetic dipole against the measured
field rate. This is the simplest closed loop in the series.

Builds on: 03_sensors (magnetometer readings now feed a controller) and
01_satellite_geometry (a tumbling spacecraft, now actively damped).

Run from the repository root:
    python GenADCS/examples/genadcs_examples/04_detumble_magnetorquers.py [Rust|C|Python] [--show] [--save DIR]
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
    ResultsFormat,
    Satellite,
    SatelliteGeometry,
    State,
    simulate,
)
from GenADCS.backends.python.hardware import ADCSMode, ADCSStateMachine, BDot
from GenADCS.backends.python.hardware.ADCS_subsystem.goals import NoGoal
from GenADCS.backends.python.hardware.ADCS_subsystem.sensors import Magnetometer
from GenADCS.backends.shared.plotting import (
    BodyAngularRatePlot,
    CommandedMagneticDipolePlot,
    plot,
)

IDENTITY = np.array([1.0, 0.0, 0.0, 0.0])


def main(backend: str = "Rust", show: bool = False, save: Path | None = None):
    if not show:
        matplotlib.use("Agg")

    magnetorquers = [
        Magnetorquer(position=(0.0, 0.0, 0.0), orientation=tuple(axis), max_dipole=1.0)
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
    adcs = ADCSSubsystem(
        magnetorquers=magnetorquers,
        sensors=[magnetometer],
        N=2,
        state_machine=ADCSStateMachine(
            initial="detumble",
            modes=[ADCSMode("detumble", goal=NoGoal(), controller=BDot(gain=5e5))],
        ),
    )
    satellite = Satellite(
        geometry=SatelliteGeometry(mass=12.0, inertia=np.diag((0.15, 0.12, 0.08)), panels=[]),
        adcs=adcs,
    )
    environment = Environment(planetary_body=Earth(), magnetic_field=IGRF14())
    initial = State(
        attitude=AttitudeState(orientation=(1.0, 0.0, 0.0, 0.0), rates=(0.08, -0.06, 0.05)),
        orbit=OrbitalState.from_cartesian(
            position=(6_878_137.0, 0.0, 0.0),
            velocity=(0.0, 5_382.9, 5_382.9),
            julian_date=2_461_000.5,
        ),
    )
    solver = CoupledSolver(CoupledRK4Propagator(dt=0.5), tf=600.0, progress=False)
    result = simulate(
        satellite,
        environment,
        DynamicsConfig(forces=[], torques=[]),
        initial,
        solver,
        backend=backend,
        onboard_inputs=OnboardInputs(attitude="ideal", angular_rate="ideal", orbit="ideal"),
        resultsformat=ResultsFormat(N=4, satellite_rate=True, commanded_magnetic_dipole=True),
    )

    run = result.satellites["sat_000"]
    rates = np.linalg.norm(run.satellite_rate, axis=1)
    print(f"{result.backend}: B-dot detumble, magnetorquers only, {len(run.times_s)} samples")
    print(f"body rate: {rates[0]:.4f} -> {rates[-1]:.4f} rad/s")

    fig, _ = plot(
        result,
        BodyAngularRatePlot(title="Body angular rate"),
        CommandedMagneticDipolePlot(title="Commanded magnetic dipole"),
        layout=(2, 1),
        title="04 - B-dot detumble",
        show=show,
    )
    if save is not None:
        save.mkdir(parents=True, exist_ok=True)
        fig.savefig(save / "04_detumble_magnetorquers.png", dpi=150)
        print(f"saved {save / '04_detumble_magnetorquers.png'}")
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
