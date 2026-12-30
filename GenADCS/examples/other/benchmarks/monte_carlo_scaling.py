"""Benchmark sequential vs. parallel Monte Carlo execution across backends.

Run from the repository root:
    venv/bin/python -m GenADCS.examples.other.benchmarks.monte_carlo_scaling
    venv/bin/python -m GenADCS.examples.other.benchmarks.monte_carlo_scaling --estimator srukf --steps 180 --dt 0.1

The default measures propagation only. Both filter workloads use a 9-state
augmented filter with a gyro bias and a measurement at every integration step.
The speedup column compares worker counts within one build. Compare the
sequential times across builds to measure an estimator change.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys
from time import perf_counter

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
    OrbitalState,
    ResultsFormat,
    Satellite,
    SatelliteGeometry,
    State,
    simulate,
    simulate_mc,
)
from GenADCS.backends.python.dynamics import ZonalForceModel
from GenADCS.backends.python.hardware.ADCS_subsystem import (
    AugmentedAttitudeSRUKF,
    AugmentedAttitudeUKF,
)
from GenADCS.backends.python.hardware.ADCS_subsystem.sensors import Gyroscope


def _normalize(v: np.ndarray) -> np.ndarray:
    return v / np.linalg.norm(v)


def _adcs(estimator: str) -> ADCSSubsystem:
    if estimator == "none":
        return ADCSSubsystem(N=1)
    cls = {"ukf": AugmentedAttitudeUKF, "srukf": AugmentedAttitudeSRUKF}[estimator]
    q = np.array([1.0, 0.0, 0.0, 0.0])
    gyro = Gyroscope(np.zeros(3), q, q, 10.0, np.eye(3) * 1e-6, np.zeros(3), estimate_bias=True)
    attitude_filter = cls(
        q,
        np.zeros(3),
        np.diag([1e-6] * 6 + [1e-9] * 3),
        1e-10,
        sensor_bias_psd=1e-14,
        initial_sensor_bias=np.zeros(3),
    )
    return ADCSSubsystem(N=1, sensors=[gyro], estimator=attitude_filter)


def _build_workload(steps: int, dt: float, estimator: str = "none"):
    geometry = SatelliteGeometry(mass=12.0, inertia=np.diag((0.13, 0.10, 0.05)), panels=[])
    satellite = Satellite(geometry=geometry, adcs=_adcs(estimator))
    environment = Environment(planetary_body=Earth())
    dynamics = DynamicsConfig(
        forces=[ZonalForceModel(geometry, environment, degrees=(2,))],
        torques=[],
    )
    state = State(
        attitude=AttitudeState(orientation=(1.0, 0.0, 0.0, 0.0), rates=(0.01, -0.015, 0.02)),
        orbit=OrbitalState.from_cartesian(
            position=(6_878_137.0, 0.0, 0.0),
            velocity=(0.0, 7_612.6, 0.0),
            julian_date=2_461_000.5,
        ),
    )
    solver = CoupledSolver(CoupledRK4Propagator(dt=dt), tf=steps * dt, progress=True)
    rf = ResultsFormat(
        satellite_attitude=True,
        satellite_rate=True,
        satellite_wheel_momenta=False,
        estimated_rate=estimator != "none",
        estimated_sensor_biases=estimator != "none",
        N=10,
    )
    mc_config = MCConfig(
        q=lambda rng: _normalize(rng.standard_normal(4)),
        w=lambda rng: _normalize(rng.standard_normal(3)) * (rng.uniform(0.1, 1.0) * np.pi / 180.0),
        mass=lambda rng: rng.uniform(11.0, 13.0),
    )
    return satellite, environment, dynamics, state, solver, rf, mc_config


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark sequential vs. parallel simulate_mc()")
    parser.add_argument("--backends", nargs="+", default=["Python", "C", "Rust"])
    parser.add_argument("--estimator", choices=("none", "ukf", "srukf"), default="none")
    parser.add_argument("--runs", type=int, default=8)
    parser.add_argument("--steps", type=int, default=10_000)
    parser.add_argument("--dt", type=float, default=0.25)
    parser.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 1))
    parser.add_argument(
        "--parallel-only",
        action="store_true",
        help="Run only the parallel Monte Carlo pass (skip sequential baseline)",
    )
    args = parser.parse_args()

    sat, env, dyn, state, solver, rf, mc_cfg = _build_workload(args.steps, args.dt, args.estimator)
    print(f"Estimator = {args.estimator}")

    print(f"Monte Carlo scaling benchmark: {args.runs} runs x {args.steps} steps, workers={args.workers}")
    if args.parallel_only:
        print(f"{'Backend':<10} {'Parallel (s)':>14}")
        print("-" * 26)
    else:
        print(f"{'Backend':<10} {'Sequential (s)':>16} {'Parallel (s)':>14} {'Speedup':>10}")
        print("-" * 54)

    for backend in args.backends:
        # Warm up JIT / native runtime before timing
        _ = simulate(sat, env, dyn, state, solver, backend=backend, resultsformat=rf, seed=0)

        t_seq = None
        seq = None
        if not args.parallel_only:
            t0 = perf_counter()
            seq = simulate_mc(
                sat, env, dyn, state, solver, mc_cfg,
                n_runs=args.runs, backend=backend, resultsformat=rf, seed=0, max_workers=1,
            )
            t_seq = perf_counter() - t0

        t0 = perf_counter()
        par = simulate_mc(
            sat, env, dyn, state, solver, mc_cfg,
            n_runs=args.runs, backend=backend, resultsformat=rf, seed=0, max_workers=args.workers,
        )
        t_par = perf_counter() - t0

        for batch in (seq, par):
            if batch is None:
                continue
            if batch.failures or len(batch) != args.runs:
                raise RuntimeError(f"Incomplete {backend} benchmark, failures {batch.failures}")

        if seq is not None and t_seq is not None:
            fields = ["satellite_attitude", "satellite_rate"]
            if args.estimator != "none":
                fields.extend(["estimated_rate", "estimated_sensor_biases"])
            for trial in range(args.runs):
                for field in fields:
                    left = seq[trial].satellites["sat_000"].fields[field]
                    right = par[trial].satellites["sat_000"].fields[field]
                    np.testing.assert_array_equal(left, right)
                    if not np.isfinite(left).all():
                        raise ValueError(f"Nonfinite {field} in trial {trial}")
            print(f"{backend:<10} {t_seq:>16.3f} {t_par:>14.3f} {t_seq / t_par:>9.2f}x")
        else:
            print(f"{backend:<10} {t_par:>14.3f}")


if __name__ == "__main__":
    main()
