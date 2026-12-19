"""Time a compiled control law and an ordinary Python callback in the same simulator.

Run this script with no arguments for the wheel example, then with --estimate
to add a gyro and MEKF. For the whole-process Python baseline set the environment
variable NUMBA_DISABLE_JIT=1 before starting Python and pass --n 2 --pairs 3.
"""

import argparse
import sys
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
from numba import config

sys.path.insert(0, str(Path(__file__).resolve().parents[5]))

from GenADCS import (
    ADCSSubsystem,
    AttitudeState,
    CoupledRK4Propagator,
    CoupledSolver,
    CustomController,
    DynamicsConfig,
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
from GenADCS.backends.python.hardware.ADCS_subsystem.estimator import AttitudeMEKF
from GenADCS.backends.python.hardware.ADCS_subsystem.sensors import Gyroscope

DT = 0.05


def damp(inputs, state, wheel_torque, magnetic_dipole):
    wheel_torque[0] = -inputs.params[0] * inputs.rate[2]


def scenario(controller, n, seconds, estimate):
    q = np.array([1.0, 0.0, 0.0, 0.0])
    rate = np.array([0.0, 0.0, 0.1])
    wheel = ReactionWheel((0.0, 0.0, 0.0), (0.0, 0.0, 1.0), 0.001, 0.01, 0.02)
    adcs = ADCSSubsystem(reaction_wheels=[wheel], controller=controller, N=n)
    if estimate:
        adcs.sensors = [
            Gyroscope(np.zeros(3), q, q, 1.0, np.eye(3) * 1e-6, np.zeros(3))
        ]
        adcs.estimator = AttitudeMEKF(q, rate, np.eye(6) * 1e-6, 1e-8)
    return {
        "satellite": Satellite(SatelliteGeometry(10.0, 0.1 * np.eye(3)), adcs),
        "environment": Environment(),
        "dynamics": DynamicsConfig(),
        "state": State(
            AttitudeState(q, rate),
            OrbitalState.from_cartesian(
                (6_878_137.0, 0.0, 0.0), (0.0, 7_612.6, 0.0), 2_461_000.5
            ),
            WheelMomentumState(wheel_momentum=np.zeros(1)),
        ),
        "solver": CoupledSolver(
            CoupledRK4Propagator(dt=DT), tf=float(seconds), progress=False
        ),
        "resultsformat": ResultsFormat(
            commanded_wheel_torque=True, estimated_rate=estimate
        ),
        "backend": "Python",
        "onboard_inputs": (
            OnboardInputs(wheel_momentum="ideal")
            if estimate
            else OnboardInputs(attitude="ideal", angular_rate="ideal", wheel_momentum="ideal")
        ),
    }


def run(case):
    return simulate(**case).satellites["sat_000"]


def check_histories(a, b, n, estimate):
    for field in (
        "commanded_wheel_torque",
        "satellite_rate",
        "satellite_attitude",
        "satellite_wheel_momenta",
    ):
        values = getattr(a, field)
        if not np.isfinite(values).all():
            raise ValueError(f"Non-finite {field}")
        np.testing.assert_array_equal(values, getattr(b, field))
    if estimate:
        # Estimate telemetry is blank between ADCS ticks.
        rates = a.estimated_rate
        ticks = np.arange(len(rates)) % n == 0
        if not (np.isfinite(rates[ticks]).all() and np.isnan(rates[~ticks]).all()):
            raise ValueError("Unexpected estimate sample pattern")
        np.testing.assert_array_equal(rates, b.estimated_rate)


def benchmark(n, args):
    ticks = round(args.seconds / DT) // n + 1  # includes t=0
    laws = [CustomController(damp, params=(0.05,))]
    if not config.DISABLE_JIT:
        laws.append(CustomController.from_python(damp, params=(0.05,)))
    cases = [scenario(law, n, args.seconds, args.estimate) for law in laws]

    # Compile, compare complete runs and check the call schedule outside the timer.
    reference = run(cases[0])
    if not config.DISABLE_JIT:
        check_histories(reference, run(cases[1]), n, args.estimate)
        times = []

        def trace(inputs, state, wheel_torque, magnetic_dipole):
            times.append(inputs.time_s)
            damp(inputs, state, wheel_torque, magnetic_dipole)

        traced = CustomController.from_python(trace, params=(0.05,))
        actual = run(scenario(traced, n, args.seconds, args.estimate))
        check_histories(reference, actual, n, args.estimate)
        np.testing.assert_allclose(
            times, np.arange(ticks) * n * DT, rtol=1e-10, atol=1e-10
        )

    # Alternate order to reduce bias from machine load or thermal drift.
    samples = [[] for _ in cases]
    order = list(range(len(cases)))
    for _ in range(args.pairs):
        for i in order:
            start = perf_counter()
            result = run(cases[i])
            samples[i].append(perf_counter() - start)
            del result
        order.reverse()

    base = median(samples[0])
    label = f"{1 / (DT * n):g} Hz ({ticks} ticks)"
    if config.DISABLE_JIT:
        print(f"{label}  JIT off {base * 1e3:.1f} ms")
    else:
        callback = median(samples[1])
        extra = median(b - a for a, b in zip(*samples)) / ticks
        print(
            f"{label}  compiled {base * 1e3:.1f} ms  callback {callback * 1e3:.1f} ms"
            f"  {(callback / base - 1):+.1%}  paired difference {extra * 1e6:+.2f} us/tick"
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seconds", type=int, default=600)
    parser.add_argument(
        "--pairs", type=int, default=10, help="Timed runs per controller"
    )
    parser.add_argument(
        "--n",
        type=int,
        nargs="+",
        default=[1, 2, 10, 20],
        help="RK4 steps per ADCS tick",
    )
    parser.add_argument("--estimate", action="store_true", help="Add a gyro and MEKF")
    args = parser.parse_args()
    if min(args.seconds, args.pairs, *args.n) < 1:
        parser.error("--seconds, --pairs and --n must be positive")
    feedback = "gyro and MEKF" if args.estimate else "simulated rates"
    print(f"{args.seconds} s with {feedback}, median of {args.pairs} warm runs per law")
    for n in args.n:
        benchmark(n, args)


if __name__ == "__main__":
    main()
