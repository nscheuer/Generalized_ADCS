"""Recorded rows of ``simulate`` against integer arithmetic on the step index.

A run recorded every ``N`` steps has rows at steps 0, N, 2 N, ... up to the
last whole step, at times ``step * dt``. A ``tf`` off that grid adds no row.
"""

from importlib import import_module
from types import SimpleNamespace

import numpy as np
import pytest

# Some runs here end between recorded rows. The tf-grid warning itself is
# tested in tests/conformance/propagation/test_tf_record_grid_warning.py.
pytestmark = pytest.mark.filterwarnings("ignore:Solver tf = .* recording interval:UserWarning")

_ROW_SELECTION = {
    "python": "GenADCS.backends.python.simulate",
    "cpp": "GenADCS.backends.cpp.propagation._separate",
    "rust": "GenADCS.backends.rust._simulate",
}
CASES = pytest.mark.parametrize(
    ("dt", "tf", "whole_steps"),
    [
        (0.25, 3.0, 12),
        (0.25, 3.1, 12),
        (0.25, 2.5, 10),
        # Six 100 ms steps reach the sixth-step gyroscope sample, even
        # though binary64 division gives 0.6 / 0.1 just below six.
        (0.1, 0.6, 6),
        # A real partial step must not generate that sample.
        (0.1, 0.6 - 1e-13, 5),
    ],
    ids=("on-row", "partial", "between-rows", "decimal-tick", "before-tick"),
)


def _solver(backend: SimpleNamespace, kind: str, dt: float, tf: float):
    propagation = backend.propagation
    if kind == "split":
        return backend.solver.Solver(
            orbital=backend.solver.OrbitalSolver(
                propagation.KeplerianOrbitalPropagator(dt)
            ),
            attitude=backend.solver.AttitudeSolver(
                propagation.RK4AttitudePropagator(dt)
            ),
            tf=tf,
        )
    propagator = (
        propagation.CoupledRK4Propagator(dt)
        if kind == "rk4"
        else propagation.CoupledDOP853Propagator(dt)
    )
    return backend.solver.CoupledSolver(propagator, tf=tf)


def _satellite_and_state(backend: SimpleNamespace, spin: float, sensor_every: int = 2):
    adcs = import_module(f"GenADCS.backends.{backend.name}.hardware.ADCS_subsystem")
    identity = np.array([1.0, 0.0, 0.0, 0.0])
    # A sensor can tick between recorded rows.
    gyroscope = adcs.sensors.Gyroscope(
        np.zeros(3), identity, identity, 10.0, np.eye(3) * 1e-12, np.zeros(3)
    )
    satellite = backend.hardware.Satellite(
        backend.hardware.SatelliteGeometry(10.0, np.eye(3)),
        adcs.ADCSSubsystem(sensors=[gyroscope], N=sensor_every),
    )
    environment = backend.environment.Environment()
    mu = environment.planetary_body.gravitational_parameter
    radius = 7_000_000.0
    state = backend.state.State(
        backend.state.AttitudeState(identity, [0.0, 0.0, spin]),
        backend.state.OrbitalState.from_cartesian(
            [radius, 0.0, 0.0], [0.0, float(np.sqrt(mu / radius)), 0.0], 2451545.0
        ),
    )
    return satellite, environment, state


def _check_rows(samples, dt: float, every: int, whole_steps: int, spin: float) -> None:
    steps = np.arange(0, whole_steps + 1, every)
    np.testing.assert_allclose(samples.times_s, steps * dt, rtol=1e-12, atol=0.0)
    # Torque-free spin about a principal axis: the body rate stays constant.
    rate = np.tile([0.0, 0.0, spin], (steps.size, 1))
    np.testing.assert_allclose(samples.fields["satellite_rate"], rate, atol=1e-12)
    # The gyroscope is sampled on even steps only, so rows on odd steps are empty.
    gyroscope = samples.fields["gyroscope_clean"]
    assert gyroscope.shape == (steps.size, 3)
    sampled = steps % 2 == 0
    np.testing.assert_allclose(gyroscope[sampled], rate[sampled], atol=1e-12)
    assert np.isnan(gyroscope[~sampled]).all()


def test_row_selection_keeps_every_row_of_a_twelve_day_run(
    solver_backend: SimpleNamespace,
) -> None:
    recorded_rows = import_module(_ROW_SELECTION[solver_backend.name]).recorded_rows
    # 1,060,000 s at dt = 0.1 s. RK4 rows end at step * dt.
    dt, steps = 0.1, 10_600_000
    times = np.arange(steps + 1) * dt
    for every in (1, 4):
        np.testing.assert_array_equal(
            recorded_rows(times, dt, every), np.arange(0, steps + 1, every)
        )


@pytest.mark.parametrize("kind", ("split", "rk4", "dop853"))
@CASES
def test_simulate_records_every_third_step(
    solver_backend: SimpleNamespace, kind: str, dt: float, tf: float, whole_steps: int
) -> None:
    every, spin = 3, 0.1
    satellite, environment, state = _satellite_and_state(solver_backend, spin)
    result = solver_backend.simulate(
        satellite,
        environment,
        solver_backend.config.DynamicsConfig(),
        state,
        _solver(solver_backend, kind, dt, tf),
        resultsformat=solver_backend.ResultsFormat(gyroscope_clean=True, N=every),
    )
    _check_rows(result.satellites["sat_000"], dt, every, whole_steps, spin)


@CASES
def test_simulate_constellation_records_every_third_step(
    solver_backend: SimpleNamespace, dt: float, tf: float, whole_steps: int
) -> None:
    every, spins = 3, (0.1, 0.2)
    simulate_constellation = import_module(
        f"GenADCS.backends.{solver_backend.name}.simulate_constellation"
    ).simulate_constellation
    members = [_satellite_and_state(solver_backend, spin) for spin in spins]
    result = simulate_constellation(
        [satellite for satellite, _, _ in members],
        members[0][1],
        solver_backend.config.DynamicsConfig(),
        [state for _, _, state in members],
        _solver(solver_backend, "rk4", dt, tf),
        resultsformat=solver_backend.ResultsFormat(gyroscope_clean=True, N=every),
    )
    for name, spin in zip(("sat_000", "sat_001"), spins):
        _check_rows(result.satellites[name], dt, every, whole_steps, spin)


@pytest.mark.parametrize(("dt", "steps"), [(0.3, 45), (0.1, 57)])
def test_dop853_final_sensor_tick_at_recording_stride(
    solver_backend: SimpleNamespace, dt: float, steps: int
) -> None:
    # Repeated addition lands within four epsilons of steps * dt. Grouping
    # the factors as (steps // 3) * (3 * dt) can move it outside that bound.
    tf = float(np.cumsum(np.full(steps, dt))[-1])
    satellite, environment, state = _satellite_and_state(solver_backend, 0.1, sensor_every=3)
    result = solver_backend.simulate(
        satellite,
        environment,
        solver_backend.config.DynamicsConfig(),
        state,
        _solver(solver_backend, "dop853", dt, tf),
        resultsformat=solver_backend.ResultsFormat(gyroscope_clean=True, N=3),
    )
    samples = result.satellites["sat_000"]
    np.testing.assert_allclose(samples.times_s, np.arange(0, steps + 1, 3) * dt, rtol=1e-14)
    np.testing.assert_allclose(samples.fields["gyroscope_clean"][-1], [0, 0, 0.1], atol=1e-12)


def test_constellation_sparse_sensor_fields(solver_backend: SimpleNamespace) -> None:
    simulate_constellation = import_module(
        f"GenADCS.backends.{solver_backend.name}.simulate_constellation"
    ).simulate_constellation
    active, environment, state = _satellite_and_state(solver_backend, 0.1, 2)
    silent, _, other = _satellite_and_state(solver_backend, 0.2, 3)
    silent.adcs.sensors[0].enabled = False
    result = simulate_constellation(
        [active, silent],
        environment,
        solver_backend.config.DynamicsConfig(),
        [state, other],
        _solver(solver_backend, "rk4", 0.25, 3.125),
        resultsformat=solver_backend.ResultsFormat(
            N=3, gyroscope_clean=True, gyroscope_reading=True, gnss_reading=True
        ),
    )
    # Record steps 0, 3, 6, 9, 12. Only 0, 6 and 12 are active gyro ticks.
    enabled = result.satellites["sat_000"].fields
    disabled = result.satellites["sat_001"].fields
    np.testing.assert_allclose(
        enabled["gyroscope_clean"][::2], np.tile([0.0, 0.0, 0.1], (3, 1)), atol=1e-12
    )
    assert np.isfinite(enabled["gyroscope_reading"][::2]).all()
    for name in ("gyroscope_clean", "gyroscope_reading"):
        assert np.isnan(enabled[name][1::2]).all()
        assert disabled[name].shape == (5, 3)
        assert np.isnan(disabled[name]).all()
    for fields in (enabled, disabled):
        assert fields["gnss_reading"].shape == (5, 0)
        assert "gnss_clean" not in fields
