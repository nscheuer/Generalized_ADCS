"""08 - Attitude estimation: an MEKF on magnetometer + gyroscope.

What it teaches: an ``AttitudeMEKF`` estimating attitude from the sensors of
03, while the B-dot controller of 04 uses the *estimated* attitude and rate
(``OnboardInputs`` attitude/angular_rate = "estimated") rather than truth.
The absolute knowledge error (ACE) shows how fast the filter converges from
a deliberately offset initial attitude.

Builds on: 03_sensors (magnetometer + gyroscope) and
04_detumble_magnetorquers (B-dot detumble, now driven by estimates).

Run from the repository root:
    python GenADCS/examples/genadcs_examples/08_estimator_mekf.py [Rust|C|Python] [--show] [--save DIR]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

import numpy as np

from GenADCS import (
    ADCSSubsystem,
    AttitudeState,
    CoupledRK4Propagator,
    CoupledSolver,
    DynamicsConfig,
    Earth,
    Environment,
    IGRF14,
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
from GenADCS.backends.python.hardware.ADCS_subsystem.estimator import AttitudeMEKF
from GenADCS.backends.python.hardware.ADCS_subsystem.goals import NoGoal
from GenADCS.backends.python.hardware.ADCS_subsystem.sensors import Gyroscope, Magnetometer
from GenADCS.backends.shared.plotting import (
    AbsoluteKnowledgeErrorQuaternionPlot,
    EstimatedAttitudeCovariancePlot,
    plot,
)

IDENTITY = np.array([1.0, 0.0, 0.0, 0.0])


def _knowledge_error_deg(run, index: int) -> float:
    dot = abs(float(run.satellite_attitude[index] @ run.estimated_attitude[index]))
    return float(np.rad2deg(2.0 * np.arccos(np.clip(dot, 0.0, 1.0))))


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
        saturation_value=1e-3,
        noise=(5e-8) ** 2 * np.eye(3),
        bias=np.zeros(3),
    )
    gyroscope = Gyroscope(
        position=np.zeros(3),
        orientation=IDENTITY,
        misalignment=IDENTITY,
        saturation_value=10.0,
        noise=(1e-4) ** 2 * np.eye(3),
        bias=np.zeros(3),
    )
    # Start the filter 0.1 rad off in attitude and slightly off in rate.
    initial_rate = np.array([0.08, -0.06, 0.05])
    mekf = AttitudeMEKF(
        np.array([np.cos(0.05), np.sin(0.05), 0.0, 0.0]),
        initial_rate + np.array([1e-3, -1e-3, 2e-3]),
        1e-2 * np.eye(6),
        1e-8 * np.eye(3),
    )
    adcs = ADCSSubsystem(
        magnetorquers=magnetorquers,
        sensors=[magnetometer, gyroscope],
        estimator=mekf,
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
        attitude=AttitudeState(orientation=IDENTITY, rates=tuple(initial_rate)),
        orbit=OrbitalState.from_cartesian(
            position=(6_878_137.0, 0.0, 0.0),
            velocity=(0.0, 5_382.9, 5_382.9),
            julian_date=2_461_000.5,
        ),
    )
    solver = CoupledSolver(CoupledRK4Propagator(dt=0.5), tf=300.0, progress=False)
    result = simulate(
        satellite,
        environment,
        DynamicsConfig(forces=[], torques=[]),
        initial,
        solver,
        backend=backend,
        seed=42,
        onboard_inputs=OnboardInputs(
            attitude="estimated", angular_rate="estimated", orbit="ideal"
        ),
        resultsformat=ResultsFormat(
            N=2,
            satellite_rate=True,
            estimated_attitude=True,
            estimated_rate=True,
            estimated_attitude_covariance=True,
            estimated_rate_covariance=True,
        ),
    )

    run = result.satellites["sat_000"]
    rates = np.linalg.norm(run.satellite_rate, axis=1)
    print(f"{result.backend}: MEKF (magnetometer + gyroscope), estimated onboard inputs")
    print(f"attitude knowledge error: {_knowledge_error_deg(run, 0):.3f} -> "
          f"{_knowledge_error_deg(run, -1):.3f} deg")
    print(f"body rate: {rates[0]:.4f} -> {rates[-1]:.4f} rad/s")

    fig, _ = plot(
        result,
        AbsoluteKnowledgeErrorQuaternionPlot(option="magnitude", title="Attitude knowledge error"),
        EstimatedAttitudeCovariancePlot(option="trace", title="Attitude covariance trace"),
        layout=(2, 1),
        title="08 - MEKF attitude estimation",
        show=show,
    )
    if save is not None:
        save.mkdir(parents=True, exist_ok=True)
        fig.savefig(save / "08_estimator_mekf.png", dpi=150)
        print(f"saved {save / '08_estimator_mekf.png'}")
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