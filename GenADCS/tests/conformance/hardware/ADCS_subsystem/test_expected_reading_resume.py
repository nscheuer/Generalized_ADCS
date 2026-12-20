"""A gap without an attitude estimator breaks a run of expected misses."""

import numpy as np
import pytest

from GenADCS import OnboardInputs
from GenADCS import (
    AttitudeSolver,
    AttitudeState,
    CoupledDOP853Propagator,
    CoupledRK4Propagator,
    CoupledSolver,
    DynamicsConfig,
    Environment,
    KeplerianOrbitalPropagator,
    OrbitalSolver,
    OrbitalState,
    ResultsFormat,
    RK4AttitudePropagator,
    Satellite,
    SatelliteGeometry,
    Solver,
    State,
    simulate,
)
from GenADCS.backends.python.hardware.ADCS_subsystem import ADCSSubsystem
from GenADCS.backends.python.hardware.ADCS_subsystem.estimator.attitude_estimator import (
    AttitudeMEKF,
)
from GenADCS.backends.python.hardware.ADCS_subsystem.sensors import FineEarthSensor
from GenADCS.backends.python.hardware.ADCS_subsystem.state_machine import ADCSMode, ADCSStateMachine

# Some runs here end between recorded rows. The tf-grid warning itself is
# tested in tests/conformance/propagation/test_tf_record_grid_warning.py.
pytestmark = pytest.mark.filterwarnings("ignore:Solver tf = .* recording interval:UserWarning")


def _solver(kind: str):
    if kind == "split":
        return Solver(
            orbital=OrbitalSolver(KeplerianOrbitalPropagator(1.0)),
            attitude=AttitudeSolver(RK4AttitudePropagator(1.0)),
            tf=10.0,
            progress=False,
        )
    prop = CoupledRK4Propagator if kind == "rk4" else CoupledDOP853Propagator
    return CoupledSolver(prop(dt=1.0), tf=10.0, progress=False)


@pytest.mark.parametrize("backend", ["Python", "C", "Rust"])
@pytest.mark.parametrize("solver", ["rk4", "dop853", "split"])
@pytest.mark.parametrize("every", [1, 4])
def test_missing_count_restarts_after_estimator_free_mode(
    backend: str,
    solver: str,
    every: int,
) -> None:
    # The estimate points sensor +Z at Earth. True attitude points it away
    # for the entire run. Every active estimator tick must count one miss.
    identity = np.array([1.0, 0.0, 0.0, 0.0])
    sensor = FineEarthSensor(
        np.zeros(3),
        identity,
        identity,
        np.eye(2) * 1e-8,
        np.zeros(2),
        np.full(2, 0.5),
    )
    estimator = AttitudeMEKF(identity, np.zeros(3), np.eye(6) * 1e-8, 1e-12)
    machine = ADCSStateMachine(
        initial="track",
        modes=[ADCSMode(name="track", estimator=estimator), ADCSMode(name="idle")],
        timeline=[(5.0, "idle"), (7.0, "track")],
    )
    satellite = Satellite(
        SatelliteGeometry(4.0, np.eye(3)),
        ADCSSubsystem(sensors=[sensor], state_machine=machine, N=1),
    )
    state = State(
        AttitudeState(np.array([0.0, 1.0, 0.0, 0.0]), np.zeros(3)),
        OrbitalState.from_cartesian(
            (0.0, 0.0, -6_878_137.0),
            (0.0, 7612.6, 0.0),
            julian_date=2_461_000.5,
        ),
    )
    run = simulate(
        satellite,
        Environment(),
        DynamicsConfig(),
        state,
        _solver(solver),
        backend=backend,
        resultsformat=ResultsFormat(N=every, expected_reading_missing=True, adcs_mode=True),
        onboard_inputs=OnboardInputs(orbit="ideal"),
    ).satellites["sat_000"]
    # Saving every fourth tick hides the entire gap. The counter must
    # still restart at tick 7 and show two consecutive misses at tick 8.
    modes = [0] * 5 + [1] * 2 + [0] * 4
    counts = [1, 2, 3, 4, 5, np.nan, np.nan, 1, 2, 3, 4]
    np.testing.assert_array_equal(run.fields["adcs_mode"][:, 0], modes[::every])
    np.testing.assert_array_equal(run.fields["expected_reading_missing"][:, 0], counts[::every])
