"""A result reruns itself from what its file holds, bit for bit.

The reference is the original run on the same backend: every recorded field
of the rerun must have exactly the same bytes. No other backend is involved.
"""

from __future__ import annotations

from dataclasses import dataclass, fields
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from GenADCS import OnboardInputs
from GenADCS.backends.shared.simulationresult import SimulationResult
from GenADCS.backends.shared.simulationresult.configuration import ConfigurationWarning, NotStoredError, tree

from ._compare import differences
from .conftest import (
    ESTIMATORS,
    IDENTITY,
    RUNS,
    assert_identical,
    cartesian_state,
    environment,
    results_format,
    load_backend,
    module_of,
    random_walk_gyro_run,
    rk4_run,
    rich_satellite,
    run_rich,
    satellite,
    split_run,
)


@pytest.mark.parametrize("case", tuple(RUNS))
def test_rerun_from_saved_file_is_bit_identical(api, case, tmp_path) -> None:
    sat, env, dynamics, state, solver, results = RUNS[case](api)
    original = api.simulate(sat, env, dynamics, state, solver, backend=api.backend, resultsformat=results, seed=7)
    assert original.rerunnable
    loaded = SimulationResult.load(original.save(tmp_path / "result.h5"))
    assert loaded.rerunnable and loaded.configuration["seed"] == 7
    again = loaded.rerun()
    assert_identical(original, again)
    # The rerun records the same configuration (a fixed point).
    assert tree.canonical(again.configuration) == tree.canonical(original.configuration)


@pytest.mark.parametrize("case", tuple(RUNS))
def test_inputs_equal_the_originals_field_by_field(api, case, tmp_path) -> None:
    sat, env, dynamics, state, solver, results = RUNS[case](api)
    original = api.simulate(sat, env, dynamics, state, solver, backend=api.backend, resultsformat=results, seed=3)
    inputs = SimulationResult.load(original.save(tmp_path / "result.h5")).to_inputs()
    assert set(inputs) == {
        "satellite",
        "environment",
        "dynamics",
        "state",
        "solver",
        "backend",
        "resultsformat",
        "seed",
        "onboard_inputs",
    }
    assert inputs["onboard_inputs"] == OnboardInputs()
    assert inputs["backend"] == api.backend and inputs["seed"] == 3 and inputs["resultsformat"] == results
    # The state and satellite are compared with fresh ones: the run advanced the originals.
    fresh = RUNS[case](api)
    for name, expected in (("satellite", fresh[0]), ("environment", env), ("dynamics", dynamics),
                           ("state", fresh[3]), ("solver", solver)):
        assert type(inputs[name]) is type(expected)
        assert differences(expected, inputs[name], name) == []


def test_what_a_run_changes_does_not_reach_its_record(api) -> None:
    """The configuration is taken on entry: a second run of the same objects records the same thing only if reset."""
    sat, env, dynamics, state, solver, results = random_walk_gyro_run(api)
    first = api.simulate(sat, env, dynamics, state, solver, backend=api.backend, resultsformat=results, seed=3)
    fresh = random_walk_gyro_run(api)
    second = api.simulate(*fresh[:5], backend=api.backend, resultsformat=results, seed=3)
    assert tree.canonical(first.configuration) == tree.canonical(second.configuration)
    assert_identical(first, first.rerun())


def test_seed_changes_the_noise_and_is_restored(api) -> None:
    sat, env, dynamics, state, solver, results = RUNS["coupled_rk4_sensors"](api)
    seeded = api.simulate(sat, env, dynamics, state, solver, backend=api.backend, resultsformat=results,
                          seed=2**63 + 5)
    other = api.simulate(*RUNS["coupled_rk4_sensors"](api)[:5], backend=api.backend, resultsformat=results, seed=1)
    assert (seeded.satellites["sat_000"].gyroscope_reading.tobytes()
            != other.satellites["sat_000"].gyroscope_reading.tobytes())
    assert seeded.configuration["seed"] == 2**63 + 5
    assert_identical(seeded, seeded.rerun())


def test_constellation_rerun_is_bit_identical(api, tmp_path) -> None:
    env = environment(api)
    dynamics = api.config.DynamicsConfig(torques=[api.dynamics.StaticGravityGradientModel(satellite(api).geometry)])
    solver = api.solver.CoupledSolver(api.propagation.CoupledRK4Propagator(0.5), tf=2.0, progress=False)
    states = [cartesian_state(api), cartesian_state(api, offset=1000.0)]
    sats = [satellite(api, sensors=False), satellite(api, sensors=False)]
    original = api.simulate_constellation(sats, env, dynamics, states, solver, backend=api.backend,
                                          resultsformat=results_format(api))
    assert original.configuration["constellation"] is True
    assert len(original.configuration["states"]) == 2 and len(original.configuration["dynamics"]) == 1
    loaded = SimulationResult.load(original.save(tmp_path / "constellation.h5"))
    assert set(loaded.to_inputs()) == {
        "satellites",
        "environment",
        "dynamics",
        "states",
        "solver",
        "backend",
        "resultsformat",
        "seed",
        "onboard_inputs",
    }
    assert loaded.to_inputs()["onboard_inputs"] == OnboardInputs()
    assert_identical(original, loaded.rerun())


def test_empty_estimator_models_replay_like_omission(api: SimpleNamespace) -> None:
    run = api.simulate(*split_run(api)[:5], backend=api.backend, estimator_models={})
    assert run.rerunnable
    assert_identical(run, run.rerun())


@pytest.mark.parametrize("one_shot", [False, True])
def test_repeated_plant_models_follow_their_own_member(
    api: SimpleNamespace, tmp_path: Path, one_shot: bool
) -> None:
    plant, env, dynamics, state, solver = rk4_run(api)[:5]
    twin = satellite(api)
    states = [state, cartesian_state(api, offset=1e3), cartesian_state(api, offset=2e3)]
    models = [plant, plant, None]
    run = api.simulate_constellation(
        [plant, plant, twin],
        env,
        dynamics,
        states,
        solver,
        backend=api.backend,
        resultsformat=api.ResultsFormat(satellite_position=True),
        model_satellites=iter(models) if one_shot else models,
    )
    loaded = SimulationResult.load(run.save(tmp_path / "members.h5"))
    assert_identical(run, loaded.rerun())
    data = loaded.to_inputs()
    first, second, third = data["model_satellites"]
    assert first is data["satellites"][0]
    assert second is data["satellites"][1]
    assert third is None


def test_one_satellite_for_every_state_is_passed_as_one_again(api) -> None:
    env = environment(api)
    dynamics = api.config.DynamicsConfig()
    solver = api.solver.CoupledSolver(api.propagation.CoupledRK4Propagator(0.5), tf=2.0, progress=False)
    states = [cartesian_state(api), cartesian_state(api, offset=1000.0)]
    original = api.simulate_constellation(satellite(api), env, dynamics, states, solver, backend=api.backend,
                                          resultsformat=results_format(api), seed=4)
    inputs = original.to_inputs()
    assert not isinstance(inputs["satellites"], (list, tuple)) and len(inputs["states"]) == 2
    assert_identical(original, original.rerun())


def _plain_filter_run(api: SimpleNamespace, kind: str, **options: object) -> SimulationResult:
    estimators = module_of(api, "hardware.ADCS_subsystem.estimator.attitude_estimator")
    sat = satellite(api, sensors=False)
    cov = np.eye(7 if kind == "AttitudeEKF" else 6) * 1e-5
    sat.adcs.estimator = getattr(estimators, kind)(IDENTITY, np.array([0.1, -0.05, 0.07]), cov, 0.0, **options)
    solver = api.solver.CoupledSolver(api.propagation.CoupledRK4Propagator(0.25), tf=0.5, progress=False)
    results = api.ResultsFormat(estimated_attitude=True, estimated_rate=True, estimated_covariance=True)
    env = api.env.Environment(magnetic_field=api.env.IGRF14())
    return api.simulate(
        sat,
        env,
        api.config.DynamicsConfig(),
        cartesian_state(api),
        solver,
        backend=api.backend,
        resultsformat=results,
        seed=101,
        onboard_inputs=OnboardInputs(orbit="ideal", wheel_momentum="ideal"),
    )


@pytest.mark.parametrize("kind", ("AttitudeMEKF", "AttitudeEKF", "AttitudeSequentialUKF",
                                  "AttitudeSequentialSRUKF", "AttitudeBatchedUKF"))
def test_plain_filter_before_dynamics_keeps_constant_rate(api, kind, tmp_path) -> None:
    original = _plain_filter_run(api, kind, propagation="constant_rate")
    # Version 1 files written before the dynamics predictor had none of these fields.
    config = original.satellites["sat_000"].satellite_config["estimator"]["config"]
    for key in ("propagation", "inertia", "disturbance_torques", "control_noise"):
        del config[key]
    loaded = SimulationResult.load(original.save(tmp_path / "legacy.h5"))
    assert loaded.to_inputs()["satellite"].adcs.estimator.propagation == "constant_rate"
    assert_identical(original, loaded.rerun())


@pytest.mark.parametrize("custom", [False, True])
def test_plain_filter_dynamics_round_trip(api, custom, tmp_path) -> None:
    options = {}
    if custom:
        options = {"inertia": np.diag([0.027, 0.031, 0.011]), "disturbance_torques": ("gravity_gradient", "thruster"),
                   "control_noise": np.arange(6.0) * 1e-8}
    original = _plain_filter_run(api, "AttitudeMEKF", **options)
    loaded = SimulationResult.load(original.save(tmp_path / "dynamics.h5"))
    estimator = loaded.to_inputs()["satellite"].adcs.estimator
    assert estimator.propagation == "dynamics"
    if custom:
        assert tuple(estimator.disturbance_torques) == options["disturbance_torques"]
        np.testing.assert_array_equal(estimator.inertia, options["inertia"])
        np.testing.assert_array_equal(estimator.control_noise, options["control_noise"])
    assert_identical(original, loaded.rerun())


@pytest.mark.parametrize("estimator", ESTIMATORS)
def test_state_machine_obc_and_estimator_rerun_bit_identical(api, estimator, tmp_path) -> None:
    original = run_rich(api, rich_satellite(api, estimator))
    assert original.rerunnable, original.configuration.get("reason")
    loaded = SimulationResult.load(original.save(tmp_path / "rich.h5"))
    # The modes change during the run, so a dropped state machine or OBC would show.
    modes = original.satellites["sat_000"].fields
    assert len(np.unique(modes["obc_mode"])) > 1 and len(np.unique(modes["adcs_mode"])) > 1
    assert_identical(original, loaded.rerun())
    # to_satellite() gives the same satellite as the inputs do.
    assert_identical(original, run_rich(api, loaded.satellites["sat_000"].to_satellite()))


def test_storm_weather_drag_reruns_identically_and_differs_from_the_default_indices(api, tmp_path) -> None:
    """Recorded space weather is stored with the atmosphere: the rerun must not fall back to F10.7 = 150, Ap = 4."""
    start = 2460440.5
    weather = api.env.SpaceWeather.from_arrays(start, [233.2, 223.4], [176.2, 177.1], [105.0, 271.0],
                                               estimated=[True, False])
    env = api.env.Environment(atmosphere=api.env.NRLMSISE00(space_weather=weather), magnetic_field=api.env.IGRF14())
    sat = satellite(api, sensors=False)
    initial = cartesian_state(api)
    state = api.state.State(
        initial.attitude,
        api.state.OrbitalState.from_cartesian([6778137.0, 0.0, 0.0], [0.0, -6400.0, 4212.6], start + 1.0),
        initial.internal,
    )
    dynamics = api.config.DynamicsConfig(forces=[api.dynamics.ProjectedAreaDragForceModel(sat.geometry)])
    solver = api.solver.CoupledSolver(api.propagation.CoupledRK4Propagator(1.0), tf=10.0, progress=False)
    results = api.ResultsFormat(satellite_position=True, satellite_velocity=True)
    original = api.simulate(sat, env, dynamics, state, solver, backend=api.backend, resultsformat=results)
    replay = SimulationResult.load(original.save(tmp_path / "storm.h5")).rerun()
    assert_identical(original, replay)
    quiet = api.env.Environment(atmosphere=api.env.NRLMSISE00(), magnetic_field=api.env.IGRF14())
    fallback = api.simulate(sat, quiet, dynamics, state, solver, backend=api.backend, resultsformat=results)
    difference = (original.satellites["sat_000"].satellite_position
                  - fallback.satellites["sat_000"].satellite_position)
    assert np.max(np.abs(difference)) > 1e-4


def test_sensor_bias_model_reruns_identically(api) -> None:
    sat, env, dynamics, state, solver, results = random_walk_gyro_run(api)
    original = api.simulate(sat, env, dynamics, state, solver, backend=api.backend, resultsformat=results, seed=3)
    assert_identical(original, original.rerun())


@pytest.mark.parametrize("backend", ("C", "Rust"))
@pytest.mark.parametrize("case", ("coupled_rk4_sensors", "coupled_dop853_disturbances"))
def test_python_objects_run_on_a_native_backend_rerun_identically(backend, case) -> None:
    """The root API passes Python objects with backend="C"/"Rust"; the result rebuilds Python objects."""
    python = load_backend("python")
    sat, env, dynamics, state, solver, results = RUNS[case](python)
    original = python.simulate(sat, env, dynamics, state, solver, backend=backend, resultsformat=results, seed=5)
    assert (original.configuration["backend"], original.configuration["object_backend"]) == (backend, "Python")
    inputs = original.to_inputs()
    assert inputs["backend"] == backend
    assert type(inputs["environment"]).__module__.startswith("GenADCS.backends.python.")
    assert_identical(original, original.rerun())


@pytest.mark.parametrize("target", ("python", "cpp", "rust"))
def test_inputs_can_be_built_for_another_backend_and_run_there(api, target) -> None:
    """The rebuilt objects of any backend run; equal numbers across backends are not promised."""
    other = load_backend(target)
    sat, env, dynamics, state, solver, results = RUNS["coupled_rk4_sensors"](api)
    original = api.simulate(sat, env, dynamics, state, solver, backend=api.backend, resultsformat=results, seed=5)
    inputs = original.to_inputs(backend=other.backend)
    assert inputs["backend"] == other.backend
    assert type(inputs["environment"]).__module__.startswith(f"GenADCS.backends.{target}")
    moved = original.rerun(backend=other.backend)
    assert moved.backend == other.backend
    first, second = original.satellites["sat_000"], moved.satellites["sat_000"]
    assert first.times_s.tobytes() == second.times_s.tobytes()
    np.testing.assert_allclose(second.satellite_position, first.satellite_position, rtol=1e-9)


# --------------------------------------------------------------------------
# What cannot be stored is reported, never dropped
# --------------------------------------------------------------------------

@pytest.mark.parametrize("part", ["geometry", "geometry.panels[0]"])
def test_custom_geometry_preserves_samples_but_disables_replay(part, tmp_path) -> None:
    api = load_backend("python")
    sat, env, dynamics, state, solver, results = rk4_run(api)
    original = sat.geometry if part == "geometry" else sat.geometry.panels[0]

    @dataclass(slots=True)
    class Tagged(type(original)):
        tag: str = "left"

    tagged = Tagged(**{field.name: getattr(original, field.name) for field in fields(original)})
    if part == "geometry":
        sat.geometry = tagged
    else:
        sat.geometry.panels[0] = tagged
    result = api.simulate(sat, env, dynamics, state, solver, backend=api.backend, resultsformat=results, seed=7)
    assert not result.rerunnable and part in result.configuration["reason"]
    loaded = SimulationResult.load(result.save(tmp_path / "tagged.h5"))
    assert_identical(result, loaded)
    assert not loaded.rerunnable and part in loaded.configuration["reason"]
    with pytest.raises(NotStoredError, match="geometry"):
        loaded.to_inputs()
    partial = loaded.satellites["sat_000"].to_satellite(partial=True)
    np.testing.assert_array_equal(partial.geometry.panels[0].dimensions, sat.geometry.panels[0].dimensions)


def test_user_subclass_in_the_satellite_marks_the_result_not_rerunnable(api, tmp_path) -> None:
    base = __import__("GenADCS.backends.python.hardware.state_machine", fromlist=["StateMachine"]).StateMachine

    class Custom(base):
        pass

    sat = rich_satellite(api)
    sat.state_machine = Custom("science")
    result = run_rich(api, sat)
    assert not result.rerunnable and "state_machine" in result.configuration["reason"]
    loaded = SimulationResult.load(result.save(tmp_path / "custom.h5"))
    assert not loaded.rerunnable and loaded.configuration["reason"] == result.configuration["reason"]
    with pytest.raises(NotStoredError, match="state_machine"):
        loaded.rerun()
    with pytest.raises(NotStoredError, match="state_machine"):
        loaded.to_inputs()
    with pytest.raises(NotStoredError, match="state_machine"):
        loaded.satellites["sat_000"].to_satellite()
    partial = loaded.satellites["sat_000"].to_satellite(partial=True)
    assert type(partial.state_machine) is not Custom and partial.adcs.estimator is not None


def test_user_environment_model_marks_the_result_not_rerunnable(tmp_path) -> None:
    api = load_backend("python")

    class Thin(api.env.SMADAtmosphere):
        pass

    sat, _, dynamics, state, solver, results = RUNS["coupled_rk4_sensors"](api)
    env = api.env.Environment(atmosphere=Thin(), magnetic_field=api.env.IGRF14())
    result = api.simulate(sat, env, dynamics, state, solver, backend="Python", resultsformat=results)
    assert not result.rerunnable
    assert "Thin is not a GenADCS class" in result.configuration["reason"]
    loaded = SimulationResult.load(result.save(tmp_path / "thin.h5"))
    with pytest.raises(NotStoredError, match="Thin is not a GenADCS class"):
        loaded.rerun()
    with pytest.raises(NotStoredError, match="Thin is not a GenADCS class"):
        loaded.to_inputs()
    # The satellite itself was stored whole.
    assert len(loaded.satellites["sat_000"].to_satellite().adcs.sensors) == 2


def _law(inputs, state, wheel_torque, magnetic_dipole):
    wheel_torque[0] = 1e-4


def test_custom_controller_law_is_not_stored_and_must_be_attached_again(tmp_path) -> None:
    api = load_backend("python")
    controllers = __import__("GenADCS.backends.python.hardware.ADCS_subsystem.controllers",
                             fromlist=["CustomController"])
    sat, env, dynamics, state, solver, results = split_run(api)
    law = controllers.CustomController.from_python(_law, params=[0.25], state_size=2)
    sat.adcs.controller = law
    results = results_format(api, commanded_wheel_torque=True)
    original = api.simulate(
        sat,
        env,
        dynamics,
        state,
        solver,
        backend="Python",
        resultsformat=results,
        onboard_inputs=OnboardInputs(
            attitude="ideal", angular_rate="ideal", wheel_momentum="ideal"
        ),
    )
    assert original.satellites["sat_000"].commanded_wheel_torque[-1, 0] == 1e-4
    assert not original.rerunnable and "CustomController" in original.configuration["reason"]
    loaded = SimulationResult.load(original.save(tmp_path / "law.h5"))
    with pytest.raises(NotStoredError, match="CustomController law is Python code"):
        loaded.rerun()
    inputs = loaded.to_inputs()
    restored = inputs["satellite"].adcs.controller
    assert type(restored) is controllers.CustomController
    assert restored.state_size == 2 and np.asarray(restored.params).tolist() == [0.25]
    with pytest.raises(ValueError, match="Reattach the original CustomController"):
        api.simulate(**inputs)
    inputs = loaded.to_inputs()
    inputs["satellite"].adcs.controller = law
    assert_identical(original, api.simulate(**inputs))


def test_unexpected_recording_error_warns_and_is_kept_as_the_reason(api, monkeypatch) -> None:
    from GenADCS.backends.shared.simulationresult.configuration import codecs

    sat, env, dynamics, state, solver, results = split_run(api)

    def broken(*args, **kwargs):
        raise RuntimeError("planted codec failure")

    monkeypatch.setattr(codecs, "encode_solver", broken)
    with pytest.warns(ConfigurationWarning, match="planted codec failure"):
        result = api.simulate(sat, env, dynamics, state, solver, backend=api.backend, resultsformat=results)
    assert not result.rerunnable and "planted codec failure" in result.configuration["reason"]
    with pytest.raises(NotStoredError, match="planted codec failure"):
        result.rerun()


def test_unrecordable_model_does_not_replay_with_the_plant(tmp_path: Path) -> None:
    api = load_backend("python")

    class CustomGeometry(api.hardware.SatelliteGeometry):
        pass

    model = satellite(api, sensors=False)
    model.geometry = CustomGeometry(4.0, np.eye(3))
    result = api.simulate(*split_run(api)[:5], model_satellite=model)
    loaded = SimulationResult.load(result.save(tmp_path / "unrecordable.h5"))
    assert not loaded.rerunnable
    with pytest.raises(NotStoredError, match="model satellite.*CustomGeometry"):
        loaded.rerun()


def test_incomplete_model_block_cannot_replay_as_the_plant(api: SimpleNamespace) -> None:
    model = satellite(api, sensors=False)
    run = api.simulate(*split_run(api)[:5], backend=api.backend, model_satellite=model)
    assert run.configuration["version"] == 4
    del run.configuration["estimator_models"]
    with pytest.raises(NotStoredError, match="estimator model"):
        run.rerun()


def test_model_dipole_survives_replay(api: SimpleNamespace, tmp_path: Path) -> None:
    from GenADCS.backends.shared.montecarlo_model import with_model_dipole

    plant = satellite(api, sensors=False)
    expected = np.array([0.004, -0.01, 0.003])
    model = with_model_dipole(plant, expected)
    run = api.simulate(*split_run(api)[:5], backend=api.backend, model_satellite=model)
    model.model_residual_dipole[:] = 0.0
    import h5py  # pyright: ignore[reportMissingTypeStubs]

    path = run.save(tmp_path / "dipole.h5")
    replay = SimulationResult.load(path).rerun()
    assert_identical(run, replay)
    with h5py.File(replay.save(tmp_path / "replay.h5"), "r") as file:
        moment = file["configuration/estimator_models/hardware/000001/moment"]
        assert isinstance(moment, h5py.Dataset)
        np.testing.assert_array_equal(np.asarray(moment), expected)


def test_unknown_configuration_version_is_a_clear_error(api, tmp_path) -> None:
    import h5py

    sat, env, dynamics, state, solver, results = split_run(api)
    result = api.simulate(sat, env, dynamics, state, solver, backend=api.backend, resultsformat=results)
    path = result.save(tmp_path / "result.h5")
    with h5py.File(path, "r+") as file:
        file["configuration"].attrs["version"] = 999
    loaded = SimulationResult.load(path)
    with pytest.raises(ValueError, match="Unsupported run configuration version 999"):
        loaded.rerun()
    with h5py.File(path, "r+") as file:
        file["configuration"].attrs["version"] = 4
        file["configuration/solver"].attrs["name"] = "WarpSolver"
    with pytest.raises(ValueError, match="unknown solver type 'WarpSolver'"):
        SimulationResult.load(path).rerun()


def test_changing_returned_inputs_does_not_change_the_next_rerun(api, tmp_path) -> None:
    sat, env, dynamics, state, solver, results = RUNS[tuple(RUNS)[0]](api)
    original = api.simulate(sat, env, dynamics, state, solver, backend=api.backend, resultsformat=results, seed=7)
    loaded = SimulationResult.load(original.save(tmp_path / "result.h5"))
    first = loaded.to_inputs()
    rates = np.array(first["state"].attitude.rates, dtype=float)
    first["state"].attitude.rates[0] = rates[0] + 0.25
    again = loaded.to_inputs()
    np.testing.assert_array_equal(np.asarray(again["state"].attitude.rates, dtype=float), rates)
    assert_identical(original, loaded.rerun())
