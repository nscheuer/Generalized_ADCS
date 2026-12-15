"""A dipole state needs a magnetic field even with no magnetic hardware."""

import numpy as np
import pytest

from GenADCS import (
    ADCSSubsystem,
    AttitudeState,
    AugmentedAttitudeMEKF,
    CoupledRK4Propagator,
    CoupledSolver,
    DynamicsConfig,
    Environment,
    OrbitalState,
    Satellite,
    SatelliteGeometry,
    State,
    simulate,
    simulate_constellation,
)
from GenADCS.backends.python.hardware.ADCS_subsystem import ADCSMode, ADCSStateMachine


@pytest.mark.parametrize("backend", ("Python", "C", "Rust"))
@pytest.mark.parametrize("location", ("subsystem", "mode", "fleet"))
def test_residual_dipole_estimator_requires_field(backend: str, location: str) -> None:
    """Validate even a later member of a fleet, independent of the result fields."""
    q = np.array([1.0, 0.0, 0.0, 0.0])
    estimator = AugmentedAttitudeMEKF(
        q,
        np.zeros(3),
        1e-5 * np.eye(9),
        0.0,
        estimate_residual_dipole=True,
        initial_residual_dipole=np.array([0.0, 0.0, 1.0]),
    )
    if location == "mode":
        mode = ADCSMode(name="track", estimator=estimator)
        adcs = ADCSSubsystem(
            state_machine=ADCSStateMachine(initial="track", modes=[mode])
        )
    else:
        adcs = ADCSSubsystem(estimator=estimator)
    geometry = SatelliteGeometry(4.0, np.eye(3))
    satellite = Satellite(geometry, adcs)
    state = State(
        AttitudeState(q, np.zeros(3)),
        OrbitalState.from_cartesian([7e6, 0.0, 0.0], [0.0, 7500.0, 0.0], 2461000.5),
    )
    solver = CoupledSolver(CoupledRK4Propagator(0.25), tf=0.25, progress=False)
    with pytest.raises(ValueError, match="estimate_residual_dipole.*magnetic_field"):
        if location == "fleet":
            simulate_constellation(
                [Satellite(geometry), satellite],
                Environment(),
                DynamicsConfig(),
                [state, state],
                solver,
                backend=backend,
            )
        else:
            simulate(
                satellite,
                Environment(),
                DynamicsConfig(),
                state,
                solver,
                backend=backend,
            )
