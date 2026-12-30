"""Compare a compiled gyro estimator and the same update called in Python.

Run with no arguments for ten warm pairs per frequency. To time the entire
simulator in Python, set NUMBA_DISABLE_JIT=1 before launching Python and
pass --n 2 --pairs 3 for the 10 Hz case.
"""

import argparse
import sys
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
from numba import config

sys.path.insert(0, str(Path(__file__).resolve().parents[6]))

from GenADCS import CustomEstimator, simulate
from GenADCS.examples.other.hardware.ADCS_subsystem.estimator.example_custom_estimator import (
    DT,
    estimate_spin,
    initial_estimate,
    scenario,
)


def run(case):
    return simulate(**case).satellites["sat_000"]


def compare(reference, other, n):
    for field in (
        "gyroscope_reading",
        "estimated_attitude",
        "estimated_rate",
        "estimated_covariance",
    ):
        values = getattr(reference, field)
        ticks = np.arange(len(values)) % n == 0
        if not (np.isfinite(values[ticks]).all() and np.isnan(values[~ticks]).all()):
            raise ValueError(f"Unexpected sample pattern in {field}")
        np.testing.assert_array_equal(values, getattr(other, field))


def benchmark(n, seconds, pairs):
    ticks = round(seconds / DT) // n + 1  # Includes the initial measurement.
    compiled = CustomEstimator(estimate_spin, **initial_estimate())
    cases = [scenario(compiled, n, seconds)]
    reference = run(cases[0])
    # Check the recursive estimate against a direct average of recorded samples.
    gyro_z = reference.gyroscope_reading[::n, 2]
    np.testing.assert_allclose(
        reference.estimated_rate[::n, 2],
        np.cumsum(gyro_z) / np.arange(1, ticks + 1),
        rtol=1e-10,
        atol=1e-12,
    )

    if not config.DISABLE_JIT:
        callback = CustomEstimator.from_python(estimate_spin, **initial_estimate())
        cases.append(scenario(callback, n, seconds))
        compare(reference, run(cases[1]), n)

        # Verify that only ADCS ticks invoke Python, without timing the log.
        times = []

        def trace(inputs, state, attitude, rate, covariance):
            times.append(inputs.time_s)
            estimate_spin(inputs, state, attitude, rate, covariance)

        traced = CustomEstimator.from_python(trace, **initial_estimate())
        compare(reference, run(scenario(traced, n, seconds)), n)
        np.testing.assert_allclose(
            times, np.arange(ticks) * n * DT, atol=1e-10, rtol=1e-10
        )

    # Alternate order to reduce timing bias. Scenario setup and warm-up are excluded.
    samples = [[] for _ in cases]
    order = list(range(len(cases)))
    for _ in range(pairs):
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
        elapsed = median(samples[1])
        extra = median(b - a for a, b in zip(*samples)) / ticks
        print(
            f"{label}  compiled {base * 1e3:.1f} ms  callback {elapsed * 1e3:.1f} ms"
            f"  {(elapsed / base - 1):+.1%}  paired difference {extra * 1e6:+.2f} us/tick"
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seconds", type=int, default=600)
    parser.add_argument(
        "--pairs", type=int, default=10, help="Timed runs per estimator"
    )
    parser.add_argument(
        "--n",
        type=int,
        nargs="+",
        default=[1, 2, 10, 20],
        help="RK4 steps per ADCS tick",
    )
    args = parser.parse_args()
    if min(args.seconds, args.pairs, *args.n) < 1:
        parser.error("--seconds, --pairs and --n must be positive")
    print(f"{args.seconds} s, median of {args.pairs} warm runs per estimator")
    for n in args.n:
        benchmark(n, args.seconds, args.pairs)


if __name__ == "__main__":
    main()
