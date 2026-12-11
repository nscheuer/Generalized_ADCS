"""``SatelliteResult.to_satellite()`` puts the saved state machine in ``state_machine``.

The three ``Satellite`` constructors order their optional arguments
differently: Python takes ``(geometry, adcs, obc, state_machine)``, C++ and
Rust take ``(geometry, adcs, state_machine, obc)``. The rebuild therefore
passes them by keyword. A positional call put the state machine into the
Python satellite's ``obc`` slot, and simulating the rebuilt satellite failed.
"""

import numpy as np
import pytest

from GenADCS import (
    ADCSSubsystem,
    AttitudeState,
    CoupledRK4Propagator,
    CoupledSolver,
    DynamicsConfig,
    Earth,
    Environment,
    OrbitalState,
    ResultsFormat,
    Satellite,
    SatelliteGeometry,
    State,
    simulate,
)
from GenADCS.backends.python.hardware import StateMachine

RADIUS = 7_000_000.0


def _simulate(satellite, backend: str):
    environment = Environment(planetary_body=Earth())
    speed = float(np.sqrt(environment.planetary_body.gravitational_parameter / RADIUS))
    state = State(
        attitude=AttitudeState(orientation=(1.0, 0.0, 0.0, 0.0), rates=(0.01, -0.02, 0.03)),
        orbit=OrbitalState.from_cartesian(
            position=(RADIUS, 0.0, 0.0), velocity=(0.0, speed, 0.0), julian_date=2_461_000.5
        ),
    )
    result = simulate(
        satellite,
        environment,
        DynamicsConfig(forces=[], torques=[]),
        state,
        CoupledSolver(CoupledRK4Propagator(dt=0.5), tf=1.0, progress=False),
        backend=backend,
        resultsformat=ResultsFormat(N=1),
    )
    return result.satellites["sat_000"]


@pytest.mark.parametrize("backend", ["Python", "C", "Rust"])
def test_rebuilt_satellite_keeps_its_state_machine_out_of_obc(backend: str) -> None:
    satellite = Satellite(
        geometry=SatelliteGeometry(mass=4.0, inertia=0.05 * np.eye(3), panels=[]),
        adcs=ADCSSubsystem(),
        state_machine=StateMachine("science"),
    )
    rebuilt = _simulate(satellite, backend).to_satellite()

    assert rebuilt.obc is None
    assert rebuilt.state_machine.mode == "science"
    # The rebuilt Python satellite simulates again; with the state machine in
    # obc this raised AttributeError: 'StateMachine' has no 'state_machine'.
    if backend == "Python":
        assert len(_simulate(rebuilt, backend).times_s) == 3
