"""Plain UKF-family filters through ``simulate()``: C++ and Rust against Python.

Same scenarios as the conformance test next door in ``tests/conformance``
(gyro only, and gyroscope + magnetometer + star tracker from a wrong first
guess), on the split, coupled RK4 and coupled DOP853 solvers. All three
backends draw the same sensor noise for a seed, so the runs differ only by
floating-point rounding.
"""

import numpy as np
import pytest

from GenADCS.tests.conformance.hardware.ADCS_subsystem.estimators.plain_ukf_simulate_scenarios import (
    FILTERS,
    SOLVERS,
    run_gyro_only,
    run_tracking,
)

READINGS = (
    "gyroscope_reading",
    "magnetometer_reading",
    "autonomous_star_tracker_reading",
)
ESTIMATES = (
    "estimated_attitude",
    "estimated_rate",
    "estimated_attitude_covariance",
    "estimated_rate_covariance",
)


def _assert_backends_agree(run, filter_name: str, solver_name: str, atol: float) -> None:
    python = run(filter_name, solver_name, "Python")
    for backend in ("C", "Rust"):
        native = run(filter_name, solver_name, backend)
        assert native.keys() == python.keys()
        for name in READINGS:
            if name in python:
                # Same noise stream: readings agree to rounding of the model.
                np.testing.assert_allclose(
                    native[name], python[name], rtol=1e-12, atol=1e-15,
                    err_msg=f"{backend} {name}",
                )
        for name in ESTIMATES:
            assert python[name].size
            np.testing.assert_allclose(
                native[name], python[name], rtol=0.0, atol=atol,
                err_msg=f"{backend} {name}",
            )


@pytest.mark.parametrize("solver_name", SOLVERS)
@pytest.mark.parametrize("filter_name", FILTERS)
def test_gyro_only_estimates_agree_across_backends(
    filter_name: str, solver_name: str
) -> None:
    # Linear updates on rates near 1e-2 rad/s: worst difference seen 4e-16.
    _assert_backends_agree(run_gyro_only, filter_name, solver_name, atol=1e-13)


@pytest.mark.parametrize("solver_name", SOLVERS)
@pytest.mark.parametrize("filter_name", FILTERS)
def test_tracking_estimates_agree_across_backends(
    filter_name: str, solver_name: str
) -> None:
    # The first update corrects a 0.44 rad error, which amplifies rounding in
    # the sigma-point factorization: worst difference seen 6e-13, against
    # sensor noise of 1e-4 rad.
    _assert_backends_agree(run_tracking, filter_name, solver_name, atol=1e-10)
