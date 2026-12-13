"""Closed-loop magnetic controller histories on C++ and Rust against Python."""

import numpy as np
import pytest

from GenADCS.tests.conformance.hardware.ADCS_subsystem.magnetic_controller_scenarios import (
    LAWS,
    SOLVERS,
    run_magnetic_controller,
)


@pytest.mark.parametrize("solver_name", SOLVERS)
@pytest.mark.parametrize("law", LAWS)
def test_closed_loop_history_agrees_across_backends(law: str, solver_name: str) -> None:
    python = run_magnetic_controller(law, solver_name, "Python")
    for backend in ("C", "Rust"):
        native = run_magnetic_controller(law, solver_name, backend)
        for name in (
            "satellite_attitude",
            "satellite_rate",
            "magnetometer_reading",
            "gyroscope_reading",
            "commanded_magnetic_dipole",
        ):
            # Worst difference seen 3e-12 (C++ dipole, A m^2), on commands of
            # 0.1 to 0.4 A m^2 fed back for 60 s.
            np.testing.assert_allclose(
                native[name],
                python[name],
                rtol=0.0,
                atol=1e-10,
                err_msg=f"{backend} {name}",
            )
