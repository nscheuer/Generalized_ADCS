"""A run rebuilt from its saved configuration reproduces the original bit for bit.

The reference is the original run on the same backend: every recorded field
of the rerun must have exactly the same bytes. No other backend is involved.
"""

from __future__ import annotations

import json

import numpy as np
import pytest

from GenADCS.backends.shared.runconfig import RunConfig, RunConfigWarning, load_run, save_run
from GenADCS.backends.shared.simulationresult import SimulationResult

from .conftest import cartesian_state, environment, full_dynamics, satellite


def _assert_identical(first: SimulationResult, second: SimulationResult) -> None:
    assert first.backend == second.backend and first.N == second.N
    assert first.epoch_jd == second.epoch_jd
    assert first.satellites.keys() == second.satellites.keys()
    for key, sat in first.satellites.items():
        other = second.satellites[key]
        assert sat.times_s.tobytes() == other.times_s.tobytes()
        assert sat.fields.keys() == other.fields.keys()
        for name, values in sat.fields.items():
            assert values.dtype == other.fields[name].dtype, name
            assert values.tobytes() == other.fields[name].tobytes(), f"{key}.{name} differs on rerun"


def _fmt(api, **extra):
    return api.ResultsFormat(satellite_position=True, satellite_velocity=True, total_force=True,
                             total_torque=True, **extra)


def _rk4_run(api):
    env = environment(api)
    dynamics = api.config.DynamicsConfig(torques=[api.dynamics.StaticGravityGradientModel(satellite(api).geometry)])
    solver = api.solver.Solver(dynamics=dynamics, coupled=api.solver.CoupledSolver(
        api.propagation.CoupledRK4Propagator(0.5), tf=4.0, progress=False))
    fmt = _fmt(api, gyroscope_reading=True, magnetometer_reading=True)
    return satellite(api), env, dynamics, cartesian_state(api), solver, fmt


def _dop853_run(api):
    env = environment(api)
    dynamics = full_dynamics(api, env)
    solver = api.solver.CoupledSolver(
        # Long steps and tight per-state tolerances: the accepted steps depend on atol.
        api.propagation.CoupledDOP853Propagator(60.0, rtol=1e-12, atol=np.full(16, 1e-15), max_step=45.0,
                                                min_step=1e-4),
        tf=120.0, progress=False)
    return satellite(api, sensors=False), env, dynamics, cartesian_state(api), solver, _fmt(api)


def _split_run(api):
    env = api.env.Environment(magnetic_field=api.env.IGRF14())
    dynamics = api.config.DynamicsConfig()
    solver = api.solver.Solver(
        dynamics=dynamics,
        orbital=api.solver.OrbitalSolver(api.propagation.KeplerianOrbitalPropagator(0.5)),
        attitude=api.solver.AttitudeSolver(api.propagation.RK4AttitudePropagator(0.5)),
        tf=3.0, progress=False)
    return satellite(api, sensors=False), env, dynamics, cartesian_state(api), solver, _fmt(api)


RUNS = {"coupled_rk4_sensors": _rk4_run, "coupled_dop853_disturbances": _dop853_run, "split_keplerian": _split_run}


@pytest.mark.parametrize("case", tuple(RUNS))
def test_rerun_from_saved_file_is_bit_identical(api, case, tmp_path) -> None:
    sat, env, dynamics, state, solver, fmt = RUNS[case](api)
    path = save_run(tmp_path / "run.json", sat, env, dynamics, state, solver, api.backend, fmt, seed=7)
    original = api.simulate(sat, env, dynamics, state, solver, backend=api.backend, resultsformat=fmt, seed=7)

    loaded = load_run(path, allow_pickle=True)
    assert loaded.backend == api.backend and loaded.seed == 7
    assert type(loaded.environment) is type(env)
    _assert_identical(original, loaded.simulate())
    # The rebuilt objects write the same document (a fixed point).
    assert loaded.to_document()["solver"] == json.loads(path.read_text())["solver"]


@pytest.mark.parametrize("case", tuple(RUNS))
def test_result_carries_its_config_through_hdf5(api, case, tmp_path) -> None:
    sat, env, dynamics, state, solver, fmt = RUNS[case](api)
    before = RunConfig.from_objects(sat, env, dynamics, state, solver, api.backend, fmt, 3).to_json()
    original = api.simulate(sat, env, dynamics, state, solver, backend=api.backend, resultsformat=fmt, seed=3)
    after = RunConfig.from_objects(sat, env, dynamics, state, solver, api.backend, fmt, 3).to_json()

    assert original.run_config is not None
    assert original.run_config == json.loads(before)
    assert after == before  # what a run mutates does not leak into its record
    path = original.save(tmp_path / "result.h5")
    loaded = SimulationResult.load(path)
    assert loaded.run_config == original.run_config
    _assert_identical(original, RunConfig.from_result(path, allow_pickle=True).simulate())
    _assert_identical(original, RunConfig.from_result(original).simulate())


def test_constellation_rerun_is_bit_identical(api, tmp_path) -> None:
    env = environment(api)
    dynamics = api.config.DynamicsConfig(torques=[api.dynamics.StaticGravityGradientModel(satellite(api).geometry)])
    solver = api.solver.CoupledSolver(api.propagation.CoupledRK4Propagator(0.5), tf=2.0, progress=False)
    states = [cartesian_state(api), cartesian_state(api, offset=1000.0)]
    sats = [satellite(api, sensors=False), satellite(api, sensors=False)]
    original = api.simulate_constellation(sats, env, dynamics, states, solver, backend=api.backend,
                                          resultsformat=_fmt(api))
    document = original.run_config
    assert document["constellation"] is True
    assert len(document["satellites"]) == 2 and len(document["dynamics"]) == 1
    rerun = RunConfig.from_json(json.dumps(document), allow_pickle=True)
    assert rerun.constellation
    _assert_identical(original, rerun.simulate())


def test_unsavable_satellite_warns_and_leaves_run_config_empty(api) -> None:
    sat, env, dynamics, state, solver, fmt = _split_run(api)
    hw = api.hardware
    goals = __import__(f"GenADCS.backends.{api.name}.hardware.ADCS_subsystem.goals", fromlist=["QuaternionGoal"])
    hold = hw.ADCSMode(name="hold", goal=goals.QuaternionGoal(np.array([1.0, 0.0, 0.0, 0.0])),
                       controller=hw.AttitudeController(
                           feedback=hw.MRPFeedbackLinearized(kp=0.1 * np.eye(3), kd=0.5 * np.eye(3)),
                           feedforward=hw.Passthrough(), allocator=hw.L2Allocator(),
                           desaturation=hw.NoDesaturation()))
    sat.adcs.state_machine = hw.ADCSStateMachine(initial="hold", modes=[hold])
    with pytest.warns(RunConfigWarning, match="adcs.state_machine"):
        result = api.simulate(sat, env, dynamics, state, solver, backend=api.backend, resultsformat=fmt)
    assert result.run_config is None
    with pytest.raises(ValueError, match="holds no run configuration"):
        RunConfig.from_result(result)
    with pytest.raises(TypeError, match="does not save adcs.state_machine"):
        RunConfig.from_objects(sat, env, dynamics, state, solver, api.backend).to_json()


@pytest.mark.parametrize("backend", ("C", "Rust"))
@pytest.mark.parametrize("case", ("coupled_rk4_sensors", "coupled_dop853_disturbances"))
def test_python_objects_run_on_a_native_backend_rerun_identically(backend, case) -> None:
    """The root API passes Python objects with backend="C"/"Rust"; the record rebuilds native ones."""
    from .conftest import load_backend

    sat, env, dynamics, state, solver, fmt = RUNS[case](load_backend("python"))
    original = load_backend("python").simulate(sat, env, dynamics, state, solver, backend=backend,
                                               resultsformat=fmt, seed=5)
    assert (original.run_config["backend"], original.run_config["object_backend"]) == (backend, "Python")
    rerun = RunConfig.from_result(original)
    # Rebuilt as Python objects and integrated on the native backend again.
    assert (rerun.backend, rerun.object_backend) == (backend, "Python")
    assert type(rerun.environment).__module__.startswith("GenADCS.backends.python.")
    _assert_identical(original, rerun.simulate())
