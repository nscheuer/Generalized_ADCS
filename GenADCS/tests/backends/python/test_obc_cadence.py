"""OBC tick cadence of the Python ``simulate`` under ``CoupledDOP853Propagator``.

The OBC state machine ticks at steps ``0, obc.N, 2 obc.N, ...``. In a chain of
modes joined by ``After(d)``, with ``d`` shorter than one OBC period, each tick
after the first moves one mode on, so the mode index at step ``s`` counts the
ticks: ``s // obc.N``. The expected values are that integer count.
"""

import numpy as np
import pytest

from GenADCS.backends.python.config import DynamicsConfig
from GenADCS.backends.python.environment import Earth, Environment
from GenADCS.backends.python.hardware import (
    ADCSMode,
    ADCSStateMachine,
    ADCSSubsystem,
    After,
    Mode,
    NoController,
    OBCStateMachine,
    OBCSubsystem,
    Satellite,
    SatelliteGeometry,
    Transition,
)
from GenADCS.backends.python.hardware.ADCS_subsystem.goals import NoGoal
from GenADCS.backends.python.propagation import CoupledDOP853Propagator
from GenADCS.backends.python.simulate import ResultsFormat, simulate
from GenADCS.backends.python.solver import CoupledSolver
from GenADCS.backends.python.state import AttitudeState, OrbitalState, State

DT = 0.25
STEPS = 60


@pytest.mark.parametrize("progress", (False, True), ids=("one-call", "chunked"))
@pytest.mark.parametrize(
    ("adcs_every", "obc_every", "record_every"),
    [(2, 3, 2), (4, 3, 2), (2, 5, 4), (6, 1, 3)],
)
def test_dop853_ticks_the_obc_every_obc_n_steps(
    adcs_every: int, obc_every: int, record_every: int, progress: bool
) -> None:
    names = [f"mode_{index}" for index in range(STEPS // obc_every + 2)]
    satellite = Satellite(
        SatelliteGeometry(10.0, 0.1 * np.eye(3)),
        adcs=ADCSSubsystem(
            N=adcs_every,
            state_machine=ADCSStateMachine(
                initial="idle",
                modes=[ADCSMode("idle", goal=NoGoal(), controller=NoController())],
            ),
        ),
        obc=OBCSubsystem(
            N=obc_every,
            state_machine=OBCStateMachine(
                initial=names[0],
                modes=[Mode(name, bindings={"adcs": "idle"}) for name in names],
                transitions=[
                    Transition(source, target, After(0.01))
                    for source, target in zip(names[:-1], names[1:])
                ],
            ),
        ),
    )
    environment = Environment(planetary_body=Earth())
    radius = 7_000_000.0
    speed = float(np.sqrt(environment.planetary_body.gravitational_parameter / radius))
    state = State(
        AttitudeState([1.0, 0.0, 0.0, 0.0], [0.01, 0.0, 0.0]),
        OrbitalState.from_cartesian(
            [radius, 0.0, 0.0], [0.0, speed, 0.0], 2_461_000.5
        ),
    )
    result = simulate(
        satellite,
        environment,
        DynamicsConfig(forces=[], torques=[]),
        state,
        CoupledSolver(
            CoupledDOP853Propagator(DT, rtol=1e-9, atol=1e-12),
            tf=STEPS * DT,
            progress=progress,
            progress_chunk_steps=7,
        ),
        resultsformat=ResultsFormat(N=record_every, obc_mode=True),
    )
    samples = result.satellites["sat_000"]
    steps = np.arange(0, STEPS + 1, record_every)
    np.testing.assert_allclose(samples.times_s, steps * DT, rtol=0.0, atol=1e-12)
    np.testing.assert_array_equal(samples.fields["obc_mode"][:, 0], steps // obc_every)
