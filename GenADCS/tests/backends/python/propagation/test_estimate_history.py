"""A sensor clock needs valid row indices even when there are no estimates."""

import numpy as np
import pytest

import GenADCS as g
from GenADCS.backends.python.hardware.ADCS_subsystem.estimator import AttitudeMEKF
from GenADCS.backends.python.hardware.ADCS_subsystem.estimator.runtime import (
    EstimatorTable,
)
from GenADCS.backends.python.hardware.ADCS_subsystem.sensors.sensor_sampling import (
    prepare_sensors,
)
from GenADCS.backends.python.propagation.coupled_propagators._estimator_tick import (
    allocate_estimates,
)


def test_estimate_history_allocates_only_when_an_estimator_can_run():
    config = prepare_sensors([], g.Environment())
    table = EstimatorTable()
    _, empty = allocate_estimates(1001, table, config, False, 0)
    assert empty.shape == (1001, 0)
    assert empty.nbytes == 0

    # The public integration layout reserves 96 columns before the orbit
    # block, even when the orbit estimator is the only one configured.
    _, orbit = allocate_estimates(3, table, config, False, 42)
    assert orbit.shape == (3, 138)
    assert np.isnan(orbit).all()

    # A later mode can activate the first attitude estimator.
    table.register(
        AttitudeMEKF(np.array([1.0, 0.0, 0.0, 0.0]), np.zeros(3), 1e-6 * np.eye(6), 0.0)
    )
    cov_start, attitude = allocate_estimates(3, table, config, False, 0)
    assert cov_start == 7
    assert attitude.shape == (3, 96)
    assert np.isnan(attitude).all()


@pytest.mark.parametrize("solver_kind", ["rk4", "dop853", "split", "constellation"])
def test_gyro_without_estimator_keeps_its_sample_clock(solver_kind: str) -> None:
    q = np.array([1.0, 0.0, 0.0, 0.0])
    gyro = g.Gyroscope(np.zeros(3), q, q, 1.0, 1e-8 * np.eye(3), np.zeros(3))
    sat = g.Satellite(
        g.SatelliteGeometry(4.0, np.eye(3)),
        adcs=g.ADCSSubsystem(N=2, sensors=[gyro]),
    )
    state = g.State(
        g.AttitudeState(q, np.array([0.0, 0.0, 0.03])),
        g.OrbitalState.from_cartesian([7e6, 0, 0], [0, 7500, 0], 2460000.5),
    )
    if solver_kind == "split":
        solver = g.Solver(
            orbital=g.OrbitalSolver(g.KeplerianOrbitalPropagator(dt=0.25)),
            attitude=g.AttitudeSolver(g.RK4AttitudePropagator(dt=0.25)),
            tf=6.0,
            progress=False,
        )
    else:
        step = (
            g.CoupledDOP853Propagator
            if solver_kind == "dop853"
            else g.CoupledRK4Propagator
        )
        solver = g.CoupledSolver(step(dt=0.25), tf=6.0, progress=False)

    fleet = solver_kind == "constellation"
    run = g.simulate_constellation if fleet else g.simulate
    result = run(
        sat,
        g.Environment(),
        g.DynamicsConfig(),
        [state, state] if fleet else state,
        solver,
        backend="Python",
        resultsformat=g.ResultsFormat(N=3, gyroscope_clean=True),
    )
    assert len(result.satellites) == (2 if fleet else 1)
    for member in result.satellites.values():
        np.testing.assert_array_equal(member.times_s, 0.75 * np.arange(9))
        samples = member.fields["gyroscope_clean"]
        np.testing.assert_allclose(
            samples[::2], np.tile([0.0, 0.0, 0.03], (5, 1)), atol=1e-13
        )
        assert np.isnan(samples[1::2]).all()
