"""Noise-free CHAOS8 magnetometer readings on C++ and Rust against Python."""

import numpy as np
import pytest

from GenADCS.tests.conformance.solver.chaos8_simulate_scenarios import (
    DT,
    SOLVERS,
    TF,
    clean_readings,
)


@pytest.mark.parametrize("solver_name", SOLVERS)
@pytest.mark.parametrize("include_static", (False, True), ids=("core", "core+static"))
def test_readings_agree_across_backends(include_static: bool, solver_name: str) -> None:
    python = clean_readings(include_static, solver_name, "Python")
    assert python.shape == (round(TF / DT) + 1, 3)
    # The satellite turns and moves 450 km, so the reading changes by microtesla.
    assert np.abs(python[-1] - python[0]).max() > 1e-6
    for backend in ("C", "Rust"):
        np.testing.assert_allclose(
            clean_readings(include_static, solver_name, backend),
            python,
            rtol=0.0,
            atol=1e-13,  # tesla; worst seen 6e-17
            err_msg=backend,
        )
