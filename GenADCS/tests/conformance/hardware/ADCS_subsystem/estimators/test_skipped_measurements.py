"""``skipped_measurements`` counts, per sensor, the readings a filter could not use."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from GenADCS import (
    GNSS,
    ADCSSubsystem,
    AttitudeMEKF,
    AttitudeSequentialUKF,
    AttitudeState,
    AttitudeSolver,
    AugmentedAttitudeMEKF,
    CoupledDOP853Propagator,
    CoupledRK4Propagator,
    CoupledSolver,
    DynamicsConfig,
    Earth,
    Environment,
    Gyroscope,
    KeplerianOrbitalPropagator,
    OrbitalSolver,
    OrbitalState,
    RK4AttitudePropagator,
    ResultsFormat,
    Satellite,
    SatelliteGeometry,
    Solver,
    State,
    simulate,
    simulate_constellation,
)

IDENTITY = np.array([1.0, 0.0, 0.0, 0.0])
BACKENDS = ("Python", "C", "Rust")
# Two axes correlated to 1 - 1e-14: valid sensor noise, but singular as an
# innovation covariance when the prior rate is exactly known.
C = 1.0 - 1e-14
SINGULAR = 1e-6 * np.array([[1.0, C, 0.0], [C, 1.0, 0.0], [0.0, 0.0, 1.0]])


def _gyro(noise: np.ndarray) -> Gyroscope:
    return Gyroscope(np.zeros(3), IDENTITY, IDENTITY, 10.0, noise, np.zeros(3))


def _satellite(cls: Any, noises: tuple[np.ndarray, ...]) -> Satellite:
    covariance = np.diag([1e-4] * 3 + [0.0] * 3)
    # The GNSS receiver comes first: a column is the sensor's place in the
    # ADCS list, not its place among the sensors the filter reads.
    gnss = GNSS(np.eye(6), np.zeros(6))
    return Satellite(
        SatelliteGeometry(10.0, 0.1 * np.eye(3), []),
        ADCSSubsystem(
            sensors=[gnss, *(_gyro(noise) for noise in noises)],
            estimator=cls(IDENTITY, np.zeros(3), covariance, 0.0),
            N=1,
        ),
    )


def _state() -> State:
    return State(
        AttitudeState(IDENTITY, np.zeros(3)),
        OrbitalState.from_cartesian((6_878_137.0, 0.0, 0.0), (0.0, 4_563.0, 6_084.0), 2_461_000.5),
    )


def _solver() -> CoupledSolver:
    return CoupledSolver(CoupledRK4Propagator(dt=1.0), tf=4.0, progress=False)


def _split_solver() -> Solver:
    return Solver(
        orbital=OrbitalSolver(KeplerianOrbitalPropagator(dt=1.0)),
        attitude=AttitudeSolver(RK4AttitudePropagator(dt=1.0)),
        tf=4.0,
        progress=False,
    )


def _dop853_solver() -> CoupledSolver:
    return CoupledSolver(
        CoupledDOP853Propagator(dt=1.0, rtol=1e-9, atol=1e-12),
        tf=4.0,
        progress=False,
    )


ENVIRONMENT = Environment(planetary_body=Earth())
DYNAMICS = DynamicsConfig(forces=[], torques=[])


@pytest.mark.parametrize("cls", (AttitudeMEKF, AttitudeSequentialUKF, AugmentedAttitudeMEKF))
@pytest.mark.parametrize("backend", BACKENDS)
def test_counts_belong_to_the_sensor_and_survive_sparse_output(backend: str, cls: Any) -> None:
    satellite = _satellite(cls, (1e-6 * np.eye(3), SINGULAR))
    result = simulate(
        satellite,
        ENVIRONMENT,
        DYNAMICS,
        _state(),
        _solver(),
        backend=backend,
        resultsformat=ResultsFormat(N=2, skipped_measurements=True),
        seed=1,
    )
    # Rows at 0, 2 and 4 s; the updates lost at 1 and 3 s are still counted.
    np.testing.assert_array_equal(
        result.satellites["sat_000"].skipped_measurements,
        [[0.0, 0.0, 1.0], [0.0, 0.0, 3.0], [0.0, 0.0, 5.0]],
    )


@pytest.mark.parametrize("backend", BACKENDS)
def test_fleet_members_keep_their_own_counts(backend: str) -> None:
    good = _satellite(AttitudeMEKF, (1e-6 * np.eye(3),))
    bad = _satellite(AttitudeMEKF, (SINGULAR,))
    result = simulate_constellation(
        [good, bad],
        ENVIRONMENT,
        DYNAMICS,
        [_state(), _state()],
        _solver(),
        backend=backend,
        resultsformat=ResultsFormat(N=4, skipped_measurements=True),
        seed=1,
    )
    np.testing.assert_array_equal(
        result.satellites["sat_000"].skipped_measurements, np.zeros((2, 2))
    )
    np.testing.assert_array_equal(
        result.satellites["sat_001"].skipped_measurements, [[0.0, 1.0], [0.0, 5.0]]
    )


@pytest.mark.parametrize("backend", BACKENDS)
def test_one_warning_names_the_first_skip(backend: str) -> None:
    with pytest.warns(RuntimeWarning) as caught:
        result = simulate(
            _satellite(AttitudeMEKF, (SINGULAR,)),
            ENVIRONMENT,
            DYNAMICS,
            _state(),
            _solver(),
            backend=backend,
            resultsformat=ResultsFormat(),
            seed=1,
        )
    assert result.satellites["sat_000"].skipped_measurements is None
    messages = [str(w.message) for w in caught if "skipped" in str(w.message)]
    assert len(messages) == 1, messages
    assert messages[0] == (
        "measurement update of sensor 1 skipped at t = 0 s (singular innovation "
        "covariance or non-finite prediction). Record skipped_measurements to count all of them."
    )


@pytest.mark.parametrize(
    "solver_factory",
    (_split_solver, _dop853_solver),
    ids=("split", "dop853"),
)
@pytest.mark.parametrize("backend", BACKENDS)
def test_one_warning_names_the_first_skip_off_rk4(backend: str, solver_factory: Any) -> None:
    """The deferred warning must reach the split and adaptive entry points too."""
    with pytest.warns(RuntimeWarning) as caught:
        simulate(
            _satellite(AttitudeMEKF, (SINGULAR,)),
            ENVIRONMENT,
            DYNAMICS,
            _state(),
            solver_factory(),
            backend=backend,
            resultsformat=ResultsFormat(),
            seed=1,
        )
    messages = [str(w.message) for w in caught if "skipped" in str(w.message)]
    assert len(messages) == 1, messages
    assert messages[0] == (
        "measurement update of sensor 1 skipped at t = 0 s (singular innovation "
        "covariance or non-finite prediction). Record skipped_measurements to count all of them."
    )
