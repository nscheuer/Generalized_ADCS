"""Monte Carlo ensemble of reaction-wheel slews with randomized initial state, goal, and orbit.

Run from the repository root:
    venv/bin/python -m GenADCS.examples.other.monte_carlo.reaction_wheel_slew_mc
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))

from GenADCS import (
    ADCSSubsystem,
    AttitudeState,
    CoupledRK4Propagator,
    CoupledSolver,
    DynamicsConfig,
    Earth,
    Environment,
    MCConfig,
    MonteCarloResult,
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
    AttitudeController,
    L2Allocator,
    MRPFeedbackLinearized,
    Passthrough,
)
from GenADCS.backends.python.hardware.ADCS_subsystem.goals import VectorGoal
from GenADCS.backends.python.hardware.ADCS_subsystem.state_machine import (
    ADCSMode,
    ADCSStateMachine,
)


def _normalize(v: np.ndarray) -> np.ndarray:
    return v / np.linalg.norm(v)


def main() -> None:
    parser = argparse.ArgumentParser(description="Reaction-wheel slew Monte Carlo example")
    parser.add_argument("--backend", default="Rust", choices=("Python", "C", "Rust"))
    parser.add_argument("--runs", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--save", type=Path, default=None, help="Optional HDF5 output path")
    args = parser.parse_args()

    inertia = np.diag((0.25, 0.22, 0.18))
    geometry = SatelliteGeometry(mass=12.0, inertia=inertia, panels=[])
    wheels = [
        ReactionWheel((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), 5e-6, max_torque=0.05, max_momentum=0.5),
        ReactionWheel((0.0, 0.0, 0.0), (0.0, 1.0, 0.0), 5e-6, max_torque=0.05, max_momentum=0.5),
        ReactionWheel((0.0, 0.0, 0.0), (0.0, 0.0, 1.0), 5e-6, max_torque=0.05, max_momentum=0.5),
    ]
    controller = AttitudeController(
        feedback=MRPFeedbackLinearized(kp=0.08, kd=0.35),
        feedforward=Passthrough(),
        allocator=L2Allocator(),
    )
    sm = ADCSStateMachine(
        initial="point",
        modes=[ADCSMode("point", goal=VectorGoal((1.0, 0.0, 0.0)), controller=controller)],
    )
    satellite = Satellite(
        geometry=geometry,
        adcs=ADCSSubsystem(N=1, reaction_wheels=wheels, state_machine=sm),
    )
    environment = Environment(planetary_body=Earth())
    dynamics = DynamicsConfig(
        forces=[ZonalForceModel(geometry, environment, degrees=(2,))],
        torques=[],
    )
    nominal_state = State(
        attitude=AttitudeState(orientation=(1.0, 0.0, 0.0, 0.0), rates=(0.0, 0.0, 0.0)),
        orbit=OrbitalState.from_cartesian(
            position=(6_878_137.0, 0.0, 0.0),
            velocity=(0.0, 7_612.6, 0.0),
            julian_date=2_461_000.5,
        ),
        internal=WheelMomentumState(wheel_momentum=np.zeros(3)),
    )
    solver = CoupledSolver(CoupledRK4Propagator(dt=0.25), tf=120.0)
    rf = ResultsFormat(
        satellite_attitude=True,
        satellite_rate=True,
        satellite_wheel_momenta=True,
        N=4,
    )

    mc_config = MCConfig(
        q=lambda rng: _normalize(rng.standard_normal(4)),
        w=lambda rng: _normalize(rng.standard_normal(3)) * (rng.uniform(0.1, 1.0) * np.pi / 180.0),
        h=lambda rng: rng.uniform(-1e-4, 1e-4, size=3),
        goal=lambda rng: VectorGoal(inertial_vector=_normalize(rng.standard_normal(3))),
        keplerian_elements=lambda rng: (
            6_878_137.0 + rng.uniform(-15e3, 15e3),
            0.001,
            np.deg2rad(51.6),
            0.0,
            0.0,
            rng.uniform(0.0, 2.0 * np.pi),
        ),
        mass=lambda rng: rng.uniform(11.5, 12.5),
    )

    mc_result = simulate_mc(
        satellite,
        environment,
        dynamics,
        nominal_state,
        solver,
        mc_config,
        n_runs=args.runs,
        backend=args.backend,
        resultsformat=rf,
        seed=args.seed,
        onboard_inputs=OnboardInputs(
            attitude="ideal", angular_rate="ideal", wheel_momentum="ideal"
        ),
    )

    final_rates = np.array([
        np.linalg.norm(sat.satellite_rate[-1]) for sat in mc_result.satellite("sat_000")
    ])
    print(
        f"Completed {len(mc_result)} MC runs on {mc_result.backend}: "
        f"median final |w| = {np.rad2deg(np.median(final_rates)):.4f} deg/s, "
        f"max = {np.rad2deg(np.max(final_rates)):.4f} deg/s"
    )

    if args.save is not None:
        mc_result.save(args.save)
        reloaded = MonteCarloResult.load(args.save)
        print(f"Saved and verified {len(reloaded)} runs at {args.save}")


if __name__ == "__main__":
    main()
