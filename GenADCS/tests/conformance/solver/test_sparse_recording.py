"""A slower output clock must not skip estimator updates."""

import numpy as np
import pytest

import GenADCS as g
from GenADCS.backends.python.hardware.ADCS_subsystem.estimator import AttitudeMEKF

# Some runs here end between recorded rows. The tf-grid warning itself is
# tested in tests/conformance/propagation/test_tf_record_grid_warning.py.
pytestmark = pytest.mark.filterwarnings("ignore:Solver tf = .* recording interval:UserWarning")


def _satellite(q, every):
    gyro = g.Gyroscope(np.zeros(3), q, q, 1.0, 4e-6 * np.eye(3), np.zeros(3))
    return g.Satellite(
        g.SatelliteGeometry(4.0, np.eye(3)),
        adcs=g.ADCSSubsystem(
            N=every,
            sensors=[gyro],
            estimator=AttitudeMEKF(q, np.zeros(3), 1e-5 * np.eye(6), 0.0),
        ),
    )


@pytest.mark.parametrize("backend", ["Python", "C", "Rust"])
@pytest.mark.parametrize("kind", ["rk4", "dop853", "split", "constellation"])
def test_sparse_results_include_every_gyro_update(backend, kind):
    q = np.array([1.0, 0.0, 0.0, 0.0])
    state = g.State(
        g.AttitudeState(q, np.array([0.0, 0.0, 0.03])),
        g.OrbitalState.from_cartesian([7e6, 0, 0], [0, 7500, 0], 2460000.5),
    )
    dt, tf = 0.25, 7.625  # Thirty whole steps and a final half-step.
    if kind == "split":
        solver = g.Solver(
            orbital=g.OrbitalSolver(g.KeplerianOrbitalPropagator(dt)),
            attitude=g.AttitudeSolver(g.RK4AttitudePropagator(dt)),
            tf=tf,
            progress=False,
        )
    else:
        step = g.CoupledDOP853Propagator if kind == "dop853" else g.CoupledRK4Propagator
        solver = g.CoupledSolver(step(dt), tf=tf, progress=False)
    fleet = kind == "constellation"
    run = g.simulate_constellation if fleet else g.simulate
    clocks = [2, 3] if fleet else [2]
    satellites = [_satellite(q, every) for every in clocks]
    result = run(
        satellites if fleet else satellites[0],
        g.Environment(),
        g.DynamicsConfig(),
        [state, state] if fleet else state,
        solver,
        backend=backend,
        resultsformat=g.ResultsFormat(
            N=5, gyroscope_clean=True, estimated_covariance=True
        ),
    )
    assert len(result.satellites) == len(clocks)
    steps = np.arange(0, 31, 5)
    for member, every in zip(result.satellites.values(), clocks, strict=True):
        np.testing.assert_array_equal(member.times_s, steps * dt)
        mask = steps % every == 0
        gyro = member.fields["gyroscope_clean"]
        np.testing.assert_allclose(
            gyro[mask], np.tile([0.0, 0.0, 0.03], (mask.sum(), 1)), atol=1e-13
        )
        covariance = member.fields["estimated_covariance"]
        assert np.isnan(gyro[~mask]).all()
        assert np.isnan(covariance[~mask]).all()
        # Constant angular rate, no process noise. Independent gyros add
        # information on *every* tick, including the initial measurement.
        count = steps[mask] // every + 1
        variance = 1 / (1 / 1e-5 + count / 4e-6)
        np.testing.assert_allclose(
            covariance[mask].reshape(-1, 6, 6)[:, 3:, 3:],
            variance[:, None, None] * np.eye(3),
            atol=1e-14,
            rtol=0.0,
        )
