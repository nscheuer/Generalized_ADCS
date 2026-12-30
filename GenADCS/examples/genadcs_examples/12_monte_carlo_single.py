"""12 - Monte Carlo, single satellite: scatter the initial state and goal.

What it teaches: ``simulate_mc`` with one ``MCConfig`` randomizing the
initial quaternion, body rate, inertia and pointing goal over 16 runs. The
result is an ensemble, not one trajectory: the figure shows the pointing
error as mean +/- 1 sigma, and the printed median is the ensemble's final
error. Everything else (satellite, controller, orbit) is fixed.

Builds on: 05_pointing_reaction_wheels (the 3-wheel slew it randomizes) and
06_coordinate_tracking (randomized goals, here sampled around +Z).

Run from the repository root:
    python GenADCS/examples/genadcs_examples/12_monte_carlo_single.py [Rust|C|Python] [--show] [--save DIR]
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
    MCConfig,
    OnboardInputs,
    OrbitalState,
    ReactionWheel,
    ResultsFormat,
    Satellite,
    SatelliteGeometry,
    State,
    WheelMomentumState,
    simulate_mc,
)
from GenADCS.backends.python.dynamics import ZonalForceModel
from GenADCS.backends.python.hardware import (
    ADCSMode,
    ADCSStateMachine,
    AttitudeController,
    L2Allocator,
    MRPFeedbackLinearized,
    Passthrough,
)
from GenADCS.backends.python.hardware.ADCS_subsystem.goals import VectorGoal
from GenADCS.backends.shared.plotting import AbsolutePointingErrorPlot, plot


def _random_small_angle_quaternion(rng: np.random.Generator, max_angle_deg: float = 35.0) -> np.ndarray:
    axis = rng.standard_normal(3)
    axis /= np.linalg.norm(axis)
    angle = np.deg2rad(rng.uniform(-max_angle_deg, max_angle_deg))
    half = 0.5 * angle
    return np.array([np.cos(half), *(np.sin(half) * axis)], dtype=float)


def _random_goal(rng: np.random.Generator) -> VectorGoal:
    theta = rng.uniform(0.0, np.deg2rad(45.0))
    phi = rng.uniform(0.0, 2.0 * np.pi)
    vec = (np.sin(theta) * np.cos(phi), np.sin(theta) * np.sin(phi), np.cos(theta))
    return VectorGoal(inertial_vector=vec, body_axis=(0.0, 0.0, 1.0))


def _final_error_deg(run) -> float:
    dot = abs(float(run.satellite_attitude[-1] @ run.goal_attitude[-1]))
    return float(np.rad2deg(2.0 * np.arccos(np.clip(dot, 0.0, 1.0))))


def main(backend: str = "Rust", show: bool = False, save: Path | None = None):
    if not show:
        matplotlib.use("Agg")

    inertia = np.diag((0.15, 0.12, 0.08))
    geometry = SatelliteGeometry(mass=12.0, inertia=inertia, panels=[])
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
        feedback=MRPFeedbackLinearized(kp=0.08, kd=0.35),
        feedforward=Passthrough(),
        allocator=L2Allocator(),
    )
    satellite = Satellite(
        geometry=geometry,
        adcs=ADCSSubsystem(
            reaction_wheels=wheels,
            N=1,
            state_machine=ADCSStateMachine(
                initial="point",
                modes=[
                    ADCSMode(
                        "point",
                        goal=VectorGoal(inertial_vector=(1.0, 0.0, 0.0), body_axis=(0.0, 0.0, 1.0)),
                        controller=controller,
                    )
                ],
            ),
        ),
    )
    environment = Environment(planetary_body=Earth())
    dynamics = DynamicsConfig(
        forces=[ZonalForceModel(geometry, environment, degrees=(2,))], torques=[]
    )
    nominal = State(
        attitude=AttitudeState(orientation=(1.0, 0.0, 0.0, 0.0), rates=(0.0, 0.0, 0.0)),
        orbit=OrbitalState.from_cartesian(
            position=(6_878_137.0, 0.0, 0.0),
            velocity=(0.0, 7_612.6, 0.0),
            julian_date=2_461_000.5,
        ),
        internal=WheelMomentumState(wheel_momentum=np.zeros(3)),
    )
    solver = CoupledSolver(CoupledRK4Propagator(dt=0.5), tf=120.0, progress=False)
    mc_config = MCConfig(
        q=_random_small_angle_quaternion,
        w=lambda rng: rng.uniform(-0.05, 0.05, size=3),
        inertia=lambda rng: inertia * rng.uniform(0.9, 1.1, size=3),
        goal=_random_goal,
    )
    mc = simulate_mc(
        satellite,
        environment,
        dynamics,
        nominal,
        solver,
        mc_config,
        n_runs=16,
        backend=backend,
        seed=42,
        onboard_inputs=OnboardInputs(
            attitude="ideal", angular_rate="ideal", orbit="ideal", wheel_momentum="ideal"
        ),
        resultsformat=ResultsFormat(N=2, satellite_attitude=True, goal_attitude=True),
    )

    finals = np.array([_final_error_deg(run) for run in mc.satellite("sat_000")])
    print(f"{mc.backend}: {len(mc)} MC runs, failures={len(mc.failures or [])}")
    print(f"median final pointing error: {np.median(finals):.3f} deg "
          f"(max {finals.max():.3f} deg)")

    fig, _ = plot(
        mc,
        AbsolutePointingErrorPlot(option="magnitude", title="Pointing error (mean +/- 1 sigma)"),
        mode="1sigma",
        title="12 - Single-satellite Monte Carlo",
        show=show,
    )
    if save is not None:
        save.mkdir(parents=True, exist_ok=True)
        fig.savefig(save / "12_monte_carlo_single.png", dpi=150)
        print(f"saved {save / '12_monte_carlo_single.png'}")
    if not show:
        import matplotlib.pyplot as plt

        plt.close(fig)
    return mc


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("backend", nargs="?", default="Rust", choices=("Rust", "C", "Python"))
    parser.add_argument("--show", action="store_true", help="display the figure interactively")
    parser.add_argument("--save", type=Path, default=None, help="directory for the PNG figure")
    args = parser.parse_args()
    main(backend=args.backend, show=args.show, save=args.save)