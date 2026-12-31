"""A sensor clock needs valid row indices even when there are no estimates."""

from typing import Any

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
    _, empty = allocate_estimates(1001, table, config, 0, 0)
    assert empty.shape == (1001, 0)
    assert empty.nbytes == 0

    # The public integration layout reserves 96 columns before the orbit
    # block, even when the orbit estimator is the only one configured.
    _, orbit = allocate_estimates(3, table, config, 0, 42)
    assert orbit.shape == (3, 138)
    assert np.isnan(orbit).all()

    # A later mode can activate the first attitude estimator.
    table.register(
        AttitudeMEKF(np.array([1.0, 0.0, 0.0, 0.0]), np.zeros(3), 1e-6 * np.eye(6), 0.0)
    )
    cov_start, attitude = allocate_estimates(3, table, config, 0, 0)
    assert cov_start == 7
    assert attitude.shape == (3, 96)
    assert np.isnan(attitude).all()


@pytest.mark.parametrize("solver_kind", ["rk4", "dop853", "split", "constellation"])
def test_gyro_without_estimator_keeps_its_sample_clock(solver_kind: str) -> None:
    _check_gyro_clock(solver_kind)


def _check_gyro_clock(solver_kind: str) -> None:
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


@pytest.mark.parametrize("kind", ["rk4", "dop853", "split"])
def test_sparse_simulation_bounds_sensor_and_estimate_histories(monkeypatch, kind):
    """Inspect allocations before simulate() strips hidden rows from the result."""
    from importlib import import_module

    sim = import_module("GenADCS.backends.python.simulate")
    q = np.array([1.0, 0.0, 0.0, 0.0])
    gyro = g.Gyroscope(np.zeros(3), q, q, 1.0, 1e-8 * np.eye(3), np.zeros(3))
    estimator = AttitudeMEKF(q, np.zeros(3), 1e-6 * np.eye(6), 0.0)
    sat = g.Satellite(
        g.SatelliteGeometry(4.0, np.eye(3)),
        adcs=g.ADCSSubsystem(N=2, sensors=[gyro], estimator=estimator),
    )
    state = g.State(
        g.AttitudeState(q, np.array([0.0, 0.0, 0.03])),
        g.OrbitalState.from_cartesian([7e6, 0, 0], [0, 7500, 0], 2460000.5),
    )
    # 100 steps and 51 ADCS ticks. Save every 25 steps, intersecting
    # sensor ticks only at steps 0, 50 and 100.
    if kind == "split":
        solver = g.Solver(
            orbital=g.OrbitalSolver(g.KeplerianOrbitalPropagator(0.25)),
            attitude=g.AttitudeSolver(g.RK4AttitudePropagator(0.25)),
            tf=25.0,
            progress=False,
        )
        owner, name = sim, "simulate_uncoupled"
    else:
        step = g.CoupledDOP853Propagator if kind == "dop853" else g.CoupledRK4Propagator
        solver = g.CoupledSolver(
            step(0.25), tf=25.0, progress=True, progress_chunk_steps=3
        )
        owner, name = step, "_run"
    integrate = getattr(owner, name)
    shapes = []

    def capture(*args, **kwargs):
        values = integrate(*args, **kwargs)
        shapes.extend(value.shape[0] for value in values[:5])
        return values

    monkeypatch.setattr(owner, name, capture)
    rows = g.simulate(
        sat,
        g.Environment(),
        g.DynamicsConfig(),
        state,
        solver,
        resultsformat=g.ResultsFormat(N=25, gyroscope_clean=True, estimated_rate=True),
    ).satellites["sat_000"]
    np.testing.assert_array_equal(rows.times_s, np.arange(5) * 6.25)
    # Five result rows, three retained readings and at most two scratch rows.
    assert shapes[:2] == [5, 5]
    assert len(shapes) == 5 and max(shapes[2:]) <= 5
    for field in ("gyroscope_clean", "estimated_rate"):
        values = rows.fields[field]
        assert np.isfinite(values[::2]).all()
        assert np.isnan(values[1::2]).all()


def test_rk4_gyro_skips_inactive_estimators_after_initialization(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Exercise the actual chunk body so spies work even with a cached dispatcher."""
    from GenADCS.backends.python.propagation.coupled_propagators import (
        coupled_rk4_propagator as rk4,
    )

    module: Any = rk4
    dispatcher = module._integrate_chunk_dynamics
    chunk = getattr(dispatcher, "py_func", dispatcher)
    seen: list[bool] = []

    def unexpected(*args: Any, **kwargs: Any) -> None:
        pytest.fail("An estimator was called inside an estimator-free RK4 chunk")

    def inspect_chunk(*args: Any, **kwargs: Any) -> Any:
        seen.append(True)
        # Initialization can still call either helper at t=0.
        with monkeypatch.context() as hooks:
            hooks.setattr(rk4, "orbit_tick_py", unexpected)
            hooks.setattr(rk4, "estimator_tick_py", unexpected)
            return chunk(*args, **kwargs)

    monkeypatch.setattr(rk4, "_integrate_chunk_dynamics", inspect_chunk)
    _check_gyro_clock("rk4")
    assert seen


def test_rk4_orbit_only_keeps_gnss_updates_on_sparse_grid() -> None:
    """The absence of an attitude estimator must not suppress orbit updates."""
    q = np.array([1.0, 0.0, 0.0, 0.0])
    nav: Any = g.GNSS(np.diag([100.0] * 3 + [0.01] * 3), np.zeros(6))
    sat = g.Satellite(
        g.SatelliteGeometry(4.0, np.eye(3)),
        adcs=g.ADCSSubsystem(N=2, sensors=[nav], orbit_estimator=g.OrbitGNSS()),
    )
    state = g.State(
        g.AttitudeState(q, np.zeros(3)),
        g.OrbitalState.from_cartesian([7e6, 0, 0], [0, 7500, 0], 2460000.5),
    )
    api: Any = g
    member = api.simulate(
        sat,
        g.Environment(),
        g.DynamicsConfig(),
        state,
        g.CoupledSolver(g.CoupledRK4Propagator(dt=0.25), tf=3.0, progress=False),
        resultsformat=g.ResultsFormat(N=3, gnss_reading=True, estimated_position=True),
        seed=11,
    ).satellites["sat_000"]
    np.testing.assert_array_equal(member.times_s, 0.75 * np.arange(5))
    fix = member.fields["estimated_position"]
    assert np.isfinite(fix[::2]).all()
    assert np.isnan(fix[1::2]).all()
    np.testing.assert_array_equal(fix[::2], member.fields["gnss_reading"][::2, :3])
    assert fix[-1, 1] > fix[0, 1] + 20000.0
