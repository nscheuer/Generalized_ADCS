"""ADCS and OBC transitions first fire on the tick at or after the request.

Count in integer microseconds so both the event and final step are exact.
Three 300 ms binary64 steps give 0.8999999999999999 s. The 900 ms event is due
on that tick, while the 900.4 ms event must wait until 1200 ms.
"""

import numpy as np
import pytest

from GenADCS import (
    ADCSSubsystem,
    AttitudeSolver,
    AttitudeState,
    CoupledDOP853Propagator,
    CoupledRK4Propagator,
    CoupledSolver,
    DynamicsConfig,
    Environment,
    KeplerianOrbitalPropagator,
    OrbitalSolver,
    OnboardInputs,
    OrbitalState,
    ResultsFormat,
    RK4AttitudePropagator,
    Satellite,
    SatelliteGeometry,
    Solver,
    State,
    simulate,
)
from GenADCS.backends.python.hardware import (
    ADCSMode,
    ADCSStateMachine,
    After,
    Completion,
    Mode,
    OBCStateMachine,
    OBCSubsystem,
    RateBelow,
    Telecommand,
    Transition,
)

# Some runs here end between recorded rows. The tf-grid warning itself is
# tested in tests/conformance/propagation/test_tf_record_grid_warning.py.
pytestmark = pytest.mark.filterwarnings("ignore:Solver tf = .* recording interval:UserWarning")


def _solver(path: str, dt: float, tf: float):
    if path == "split":
        return Solver(
            orbital=OrbitalSolver(KeplerianOrbitalPropagator(dt=dt)),
            attitude=AttitudeSolver(RK4AttitudePropagator(dt=dt)),
            tf=tf,
            progress=False,
        )
    propagator = CoupledRK4Propagator if path == "rk4" else CoupledDOP853Propagator
    return CoupledSolver(propagator(dt=dt), tf=tf, progress=False)


@pytest.mark.parametrize("backend", ("Python", "C", "Rust"))
@pytest.mark.parametrize("path", ("rk4", "dop853", "split"))
@pytest.mark.parametrize("trigger", ("telecommand", "after", "completion", "combined"))
@pytest.mark.parametrize(
    ("dt_us", "tf_us", "when_us"),
    [
        (300_000, 1_200_000, 900_000),
        (300_000, 1_200_000, 900_400),
        (100_000, 300_000, 300_000),
        (300_000, 900_000, 900_000),
        (100_000, 299_900, 250_000),
        (30_000, 2_640_000, 2_640_000),
    ],
    ids=("on-tick", "just-later", "at-300ms", "at-900ms", "partial-last-step", "summed-tf"),
)
def test_decimal_switch_tick(backend, path, trigger, dt_us, tf_us, when_us) -> None:
    when = when_us / 1_000_000
    # No bindings between the machines. Each consumes its own schedule.
    adcs = ADCSSubsystem(
        N=1,
        state_machine=ADCSStateMachine(
            initial="a", modes=[ADCSMode("a"), ADCSMode("b")], timeline=[(when, "b")]
        ),
    )
    event = {
        "telecommand": Telecommand("GO"),
        "after": After(when),
        "completion": Completion(),
        "combined": After(when) & RateBelow(1.0),
    }
    obc = OBCSubsystem(
        N=1,
        timeline=[(when, "GO")] if trigger == "telecommand" else [],
        state_machine=OBCStateMachine(
            initial="x",
            modes=[
                Mode("x", duration=when if trigger == "completion" else None),
                Mode("y"),
            ],
            transitions=[Transition("x", "y", event[trigger])],
        ),
    )
    satellite = Satellite(SatelliteGeometry(10.0, np.eye(3)), adcs=adcs, obc=obc)
    state = State(
        AttitudeState((1.0, 0.0, 0.0, 0.0), (0.0, 0.0, 0.0)),
        OrbitalState.from_cartesian((7e6, 0.0, 0.0), (0.0, 7500.0, 0.0), 2461041.5),
    )
    tf = tf_us / 1_000_000
    if dt_us == 30_000:
        # 88 additions land just below 2.64 s, within 4 epsilons of 88 * dt.
        # Use the whole step time for both schedules, even when tf rounds down.
        tf = float(np.cumsum(np.full(88, 0.03))[-1])
    result = simulate(
        satellite,
        Environment(),
        DynamicsConfig(forces=[], torques=[]),
        state,
        _solver(path, dt_us / 1_000_000, tf),
        backend=backend,
        onboard_inputs=OnboardInputs(angular_rate="ideal"),
        resultsformat=ResultsFormat(N=1, adcs_mode=True, obc_mode=True),
    ).satellites["sat_000"]

    ticks_us = np.arange(0, tf_us + 1, dt_us)
    expected = (ticks_us >= when_us).astype(int)
    np.testing.assert_allclose(
        result.times_s, ticks_us / 1_000_000, rtol=1e-15, atol=1e-15
    )
    np.testing.assert_array_equal(
        [result.adcs_mode[:, 0], result.obc_mode[:, 0]], [expected, expected]
    )
