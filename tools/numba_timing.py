"""Measure Numba import / setup / first-simulate / warm-simulate times.

Run in a *fresh* process for a cold measurement, with a fresh
``NUMBA_CACHE_DIR`` (so Numba's on-disk kernel cache is empty)::

    NUMBA_CACHE_DIR=$(mktemp -d) PYTHONPATH="$PWD" \\
        venv/bin/python tools/numba_timing.py --scenario bare
    # warm: re-run with the *same* NUMBA_CACHE_DIR

and with ``NUMBA_DISABLE_JIT=1`` for the pure-Python floor.  The harness
times, separately:

* ``import`` -- importing GenADCS and the propagation entry points;
* ``setup`` -- building satellite / environment / state / solver (Python only);
* ``first`` -- the first ``simulate()`` call in the process (cold Numba
  compilation plus the run itself);
* ``second`` / ``third`` -- later ``simulate()`` calls with fresh setup
  objects (pure runtime once the cache is warm; with ``NUMBA_DISABLE_JIT``
  every call is the Python floor).

It also reports the Numba cache directory contents (file count and total
bytes) and peak RSS, so cache-file blow-up is visible alongside wall time.

Examples::

    python tools/numba_timing.py --scenario bare --solver rk4
    python tools/numba_timing.py --scenario mekf-rw --solver dop853 --tf 10
    NUMBA_DISABLE_JIT=1 python tools/numba_timing.py --scenario mekf-rw

A JSON summary is printed last, one line, for easy scraping.
"""

from __future__ import annotations

import argparse
import json
import os
import resource
import sys
import time


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--scenario",
        choices=("bare", "mekf", "mekf-rw"),
        default="bare",
        help="bare: empty ADCS; mekf: gyro + MEKF; mekf-rw: plus wheel + controller",
    )
    parser.add_argument(
        "--solver",
        choices=("rk4", "dop853", "split"),
        default="rk4",
        help="coupled RK4, coupled DOP853, or split Keplerian/RK4",
    )
    parser.add_argument("--dt", type=float, default=0.25, help="propagator step (s)")
    parser.add_argument("--tf", type=float, default=10.0, help="final time (s)")
    parser.add_argument(
        "--runs", type=int, default=3, help="number of simulate() calls (first is cold)"
    )
    parser.add_argument(
        "--cache-dir",
        default=None,
        help="set NUMBA_CACHE_DIR before importing numba (overrides the env)",
    )
    parser.add_argument(
        "--disable-jit",
        action="store_true",
        help="set NUMBA_DISABLE_JIT=1 before importing numba",
    )
    args = parser.parse_args()
    if args.dt <= 0:
        parser.error("--dt must be positive")
    if args.tf < 0:
        parser.error("--tf must be nonnegative")
    if args.runs < 1:
        parser.error("--runs must be >= 1")
    return args


def _cache_stats(cache_dir: str | None) -> dict[str, object]:
    if not cache_dir:
        return {"dir": None, "files": None, "bytes": None}
    files = 0
    total = 0
    for root, _dirs, names in os.walk(cache_dir):
        for name in names:
            if name.endswith((".nbc", ".nbi")):
                files += 1
                try:
                    total += os.path.getsize(os.path.join(root, name))
                except OSError:
                    pass
    return {"dir": cache_dir, "files": files, "bytes": total}


def _peak_rss_mb() -> float:
    # ru_maxrss is KiB on Linux, bytes on macOS.
    value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return value / (1024.0 if sys.platform != "darwin" else 1_000_000.0)


def main() -> int:
    args = _parse_args()
    if args.cache_dir:
        os.environ["NUMBA_CACHE_DIR"] = args.cache_dir
    if args.disable_jit:
        os.environ["NUMBA_DISABLE_JIT"] = "1"

    t0 = time.perf_counter()
    import numpy as np

    import GenADCS as g
    from importlib import import_module

    simulate_module = import_module("GenADCS.backends.python.simulate")
    from GenADCS.backends.python.config import DynamicsConfig
    from GenADCS.backends.python.environment import Environment
    from GenADCS.backends.python.hardware import (
        ADCSSubsystem,
        Satellite,
        SatelliteGeometry,
    )
    from GenADCS.backends.python.hardware.ADCS_subsystem.actuators import ReactionWheel
    from GenADCS.backends.python.hardware.ADCS_subsystem.controllers import (
        AttitudeController,
        MRPFeedbackLinearized,
    )
    from GenADCS.backends.python.hardware.ADCS_subsystem.estimator import AttitudeMEKF
    from GenADCS.backends.python.hardware.ADCS_subsystem.sensors import Gyroscope
    from GenADCS.backends.python.helpers.input_output.resultsformat import ResultsFormat
    from GenADCS.backends.python.propagation import (
        CoupledDOP853Propagator,
        CoupledRK4Propagator,
        KeplerianOrbitalPropagator,
        RK4AttitudePropagator,
    )
    from GenADCS.backends.python.solver import (
        AttitudeSolver,
        CoupledSolver,
        OrbitalSolver,
        Solver,
    )
    from GenADCS.backends.python.state import (
        AttitudeState,
        OrbitalState,
        State,
        WheelMomentumState,
    )

    import_s = time.perf_counter() - t0
    cache_dir = os.environ.get("NUMBA_CACHE_DIR")

    def build_setup():
        """Fresh satellite/state/solver; returns everything simulate() needs."""
        t_start = time.perf_counter()
        env = Environment()
        mu = env.planetary_body.gravitational_parameter
        r = 7_000_000.0
        v = float(np.sqrt(mu / r))
        identity = np.array([1.0, 0.0, 0.0, 0.0])
        wheels: list = []
        if args.scenario == "mekf":
            gyro = Gyroscope(
                np.zeros(3), identity, identity, 10.0, np.eye(3) * 1e-8, np.zeros(3)
            )
            estimator = AttitudeMEKF(
                identity, np.array([0.05, 0.05, 0.05]), np.eye(6) * 0.1, 1e-8
            )
            adcs = ADCSSubsystem(sensors=[gyro], estimator=estimator, N=2)
            record = dict(gyroscope_reading=True, estimated_attitude=True, estimated_rate=True)
        elif args.scenario == "mekf-rw":
            gyro = Gyroscope(
                np.zeros(3), identity, identity, 10.0, np.eye(3) * 1e-8, np.zeros(3)
            )
            estimator = AttitudeMEKF(
                identity, np.array([0.05, 0.05, 0.05]), np.eye(6) * 0.1, 1e-8
            )
            wheels = [
                ReactionWheel(
                    position=(0.0, 0.0, 0.0),
                    orientation=(0.0, 0.0, 1.0),
                    rotational_inertia=1e-4,
                    max_torque=0.05,
                    max_momentum=0.5,
                )
            ]
            ctrl = AttitudeController(feedback=MRPFeedbackLinearized(0.01, 0.05))
            adcs = ADCSSubsystem(
                sensors=[gyro],
                estimator=estimator,
                controller=ctrl,
                reaction_wheels=wheels,
                N=2,
            )
            record = dict(
                gyroscope_reading=True,
                estimated_attitude=True,
                estimated_rate=True,
                commanded_wheel_torque=True,
            )
        else:
            adcs = ADCSSubsystem()
            record = {}
        state = State(
            AttitudeState(identity, np.array([0.02, -0.01, 0.03])),
            OrbitalState.from_cartesian([r, 0.0, 0.0], [0.0, v, 0.0], 2461000.5),
            internal=WheelMomentumState(
                wheel_momentum=np.array([0.0]) if wheels else np.empty(0)
            ),
        )
        geom = SatelliteGeometry(mass=12.0, inertia=np.diag((0.13, 0.10, 0.05)), panels=[])
        satellite = Satellite(geom, adcs=adcs)
        dynamics = DynamicsConfig()
        resultsformat = ResultsFormat(
            N=2, satellite_position=True, satellite_velocity=True, **record
        )
        if args.solver == "rk4":
            solver = CoupledSolver(
                CoupledRK4Propagator(args.dt), tf=args.tf, progress=False
            )
        elif args.solver == "dop853":
            solver = CoupledSolver(
                CoupledDOP853Propagator(args.dt), tf=args.tf, progress=False
            )
        else:
            solver = Solver(
                orbital=OrbitalSolver(KeplerianOrbitalPropagator(args.dt)),
                attitude=AttitudeSolver(RK4AttitudePropagator(args.dt)),
                tf=args.tf,
                progress=False,
            )
        setup_s = time.perf_counter() - t_start
        return env, state, satellite, dynamics, solver, resultsformat, setup_s

    def run_once(label: str) -> float:
        env, state, satellite, dynamics, solver, resultsformat, setup_s = build_setup()
        t_start = time.perf_counter()
        result = simulate_module.simulate(
            satellite,
            env,
            dynamics,
            state,
            solver,
            resultsformat=resultsformat,
            seed=42,
            onboard_inputs=g.OnboardInputs(wheel_momentum="ideal"),
        )
        elapsed = time.perf_counter() - t_start
        # Touch the result so a lazy path cannot hide work after timing.
        member = result.satellites["sat_000"]
        _ = float(member.times_s[-1])
        print(
            f"{label}: simulate={elapsed:.4f}s setup={setup_s:.4f}s "
            f"cache={_cache_stats(cache_dir)} peak_rss_mb={_peak_rss_mb():.1f}",
            flush=True,
        )
        return elapsed

    print(
        f"GenADCS={g.__file__} scenario={args.scenario} solver={args.solver} "
        f"dt={args.dt} tf={args.tf} disable_jit={os.environ.get('NUMBA_DISABLE_JIT', '0')} "
        f"import={import_s:.4f}s",
        flush=True,
    )
    timings: dict[str, float] = {"import": import_s}
    for i in range(args.runs):
        label = "first" if i == 0 else f"run{i + 1}"
        timings[label] = run_once(label)
    summary = {
        "genadcs_file": g.__file__,
        "scenario": args.scenario,
        "solver": args.solver,
        "dt": args.dt,
        "tf": args.tf,
        "disable_jit": bool(os.environ.get("NUMBA_DISABLE_JIT")),
        "numba_cache_dir": cache_dir,
        "cache": _cache_stats(cache_dir),
        "peak_rss_mb": _peak_rss_mb(),
        "seconds": timings,
    }
    print("JSON " + json.dumps(summary), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())