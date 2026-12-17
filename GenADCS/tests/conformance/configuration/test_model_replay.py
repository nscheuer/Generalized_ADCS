"""Check the assumed hardware independently of the plant after HDF5 replay."""

from pathlib import Path
from typing import Any

import numpy as np
import pytest

from GenADCS.backends.shared.simulationresult import SimulationResult
from GenADCS.backends.shared.simulationresult.configuration import NotStoredError, tree

from .conftest import (
    assert_identical,
    cartesian_state,
    load_backend,
    make_estimator,
    rk4_run,
    satellite,
)


def _case(api: Any) -> tuple[Any, Any, Any, Any, Any, Any, Any]:
    plant, _, dynamics, state, solver, fmt = rk4_run(api)
    env = api.env.Environment(magnetic_field=api.env.IGRF14())
    geometry = api.hardware.SatelliteGeometry(4.0, np.diag([0.04, 0.03, 0.02]))
    model = api.hardware.Satellite(geometry, satellite(api).adcs)
    return plant, model, env, dynamics, state, solver, fmt


@pytest.mark.parametrize("as_mapping", (True, False))
def test_model_identity_and_explicit_truth_override(api, as_mapping, tmp_path):
    # The two estimators are different objects with the same settings.
    plant, model, env, dynamics, state, solver, fmt = _case(api)
    common = make_estimator(api, "AttitudeMEKF")
    special = make_estimator(api, "AttitudeMEKF")
    plant.adcs.estimator = common
    hw = api.hardware
    plant.adcs.state_machine = hw.ADCSStateMachine(
        initial="first",
        modes=[hw.ADCSMode("first", estimator=common), hw.ADCSMode("second", estimator=special)],
        timeline=[(1., "second")],
    )
    entries = [(special, None), (common, model)]
    overrides = dict(entries) if as_mapping else (iter(pair) for pair in entries)
    result = api.simulate(plant, env, dynamics, state, solver, api.backend, fmt, 42, model, overrides)
    assert result.rerunnable, result.configuration.get("reason")
    loaded = SimulationResult.load(result.save(tmp_path / "models.h5"))
    assert loaded.configuration["version"] == 2
    assert len(loaded.configuration["models"]["hardware"]) == 1
    inputs = loaded.to_inputs()
    adcs = inputs["satellite"].adcs
    modes = adcs.state_machine.modes
    first, second = inputs["estimator_models"]
    assert first[0] is modes[1].estimator and first[1] is None
    assert second[0] is modes[0].estimator is adcs.estimator
    assert second[1] is inputs["model_satellite"]
    assert first[0] is not second[0]
    np.testing.assert_array_equal(inputs["model_satellite"].geometry.inertia, np.diag([0.04, 0.03, 0.02]))
    replay = loaded.rerun()
    assert_identical(result, replay)
    assert tree.canonical(result.configuration) == tree.canonical(replay.configuration)


@pytest.mark.parametrize("shared", (False, True))
def test_constellation_model_shape_and_replay(api, shared, tmp_path):
    plant, model, env, dynamics, state, solver, fmt = _case(api)
    solver = api.solver.CoupledSolver(api.propagation.CoupledRK4Propagator(0.5), tf=1.0, progress=False)
    states = [state, cartesian_state(api, offset=1000.)]
    result = api.simulate_constellation(
        plant, env, dynamics, states, solver, backend=api.backend, resultsformat=fmt,
        model_satellites=model if shared else iter([plant, model]),
    )
    loaded = SimulationResult.load(result.save(tmp_path / "models.h5"))
    inputs = loaded.to_inputs()
    if shared:
        assumed = inputs["model_satellites"]
    else:
        first, assumed = inputs["model_satellites"]
        assert first is inputs["satellites"]
    np.testing.assert_array_equal(assumed.geometry.inertia, np.diag([0.04, 0.03, 0.02]))
    assert_identical(result, loaded.rerun())


@pytest.mark.parametrize("source", ("model_satellite", "estimator_models", "model_satellites"))
def test_incomplete_model_is_never_replaced_by_truth(source, tmp_path):
    api = load_backend("python")
    plant, model, env, dynamics, state, solver, fmt = _case(api)
    from GenADCS.backends.python.hardware.state_machine import StateMachine

    class Custom(StateMachine):
        pass

    model.state_machine = Custom("science")
    plant.adcs.estimator = make_estimator(api, "AttitudeMEKF")
    if source == "model_satellites":
        result = api.simulate_constellation(
            plant, env, dynamics, [state], solver, resultsformat=fmt, model_satellites=[model],
        )
    else:
        value = model if source == "model_satellite" else iter([(plant.adcs.estimator, model)])
        result = api.simulate(plant, env, dynamics, state, solver, resultsformat=fmt, **{source: value})
    loaded = SimulationResult.load(result.save(tmp_path / "incomplete.h5"))
    assert not loaded.rerunnable
    for method in (loaded.to_inputs, loaded.rerun):
        with pytest.raises(NotStoredError, match="model satellite"):
            method()


def test_model_with_custom_geometry_cannot_silently_lose_its_frame(tmp_path: Path) -> None:
    api = load_backend("python")
    plant, model, env, dynamics, state, solver, fmt = _case(api)

    class TaggedGeometry(api.hardware.SatelliteGeometry):
        frame_id = "payload"

    model.geometry = TaggedGeometry(4.0, np.diag([0.04, 0.03, 0.02]))
    plant.adcs.estimator = make_estimator(api, "AttitudeMEKF")
    result = api.simulate(
        plant, env, dynamics, state, solver, resultsformat=fmt, model_satellite=model
    )
    loaded = SimulationResult.load(result.save(tmp_path / "geometry.h5"))
    assert not loaded.rerunnable
    for method in (loaded.to_inputs, loaded.rerun):
        with pytest.raises(NotStoredError, match="model satellite.*geometry"):
            method()


def test_invalid_model_references_are_never_replayed():
    api = load_backend("python")
    plant, model, env, dynamics, state, solver, fmt = _case(api)
    plant.adcs.estimator = make_estimator(api, "AttitudeMEKF")
    result = api.simulate(plant, env, dynamics, state, solver, resultsformat=fmt,
                          model_satellite=model, estimator_models=[(plant.adcs.estimator, None)])
    block = result.configuration["models"]
    result.configuration["version"] = 1
    with pytest.raises(ValueError, match="model satellite"):
        result.rerun()
    result.configuration["version"] = 2
    entry = block["estimator_models"][0]
    for key, invalid in (("model", -1), ("model", 2), ("model", False), ("index", 1), ("index", -1)):
        old = entry[key]
        entry[key] = invalid
        with pytest.raises(ValueError, match="model"):
            result.to_inputs()
        entry[key] = old
    block["estimator_models"].append(dict(entry))
    with pytest.raises(ValueError, match="duplicate estimator model"):
        result.rerun()
    result.configuration.pop("models")
    with pytest.raises(ValueError, match="model satellite"):
        result.to_inputs()


@pytest.mark.parametrize("target", ("Python", "C", "Rust"))
def test_overrides_attach_to_rebuilt_backend_estimators(api, target):
    plant, model, env, dynamics, state, solver, fmt = _case(api)
    plant.adcs.estimator = make_estimator(api, "AttitudeMEKF")
    result = api.simulate(plant, env, dynamics, state, solver, resultsformat=fmt, backend=api.backend,
                          estimator_models=[(plant.adcs.estimator, model)])
    inputs = result.to_inputs(backend=target)
    [(estimator, assumed)] = inputs["estimator_models"]
    assert estimator is inputs["satellite"].adcs.estimator
    assert type(assumed) is type(inputs["satellite"])
    np.testing.assert_array_equal(assumed.geometry.inertia, np.diag([0.04, 0.03, 0.02]))
    assert result.rerun(backend=target).backend == target


def test_repeated_plant_and_equal_copy_keep_distinct_model_references(api, tmp_path):
    plant, _, env, dynamics, first, _, fmt = _case(api)
    twin = satellite(api)
    states = [first, cartesian_state(api, offset=1000.), cartesian_state(api, offset=2000.)]
    solver = api.solver.CoupledSolver(api.propagation.CoupledRK4Propagator(0.5), tf=1., progress=False)
    result = api.simulate_constellation(
        [plant, plant, twin], env, dynamics, states, solver, backend=api.backend, resultsformat=fmt,
        model_satellites=[plant, plant, twin],
    )
    loaded = SimulationResult.load(result.save(tmp_path / "aliases.h5"))
    assert_identical(result, loaded.rerun())
    inputs = loaded.to_inputs()
    a, b, c = inputs["satellites"]
    first_model, second_model, third_model = inputs["model_satellites"]
    assert first_model is a is b is second_model
    assert third_model is c and c is not a
    # Changing one rebuilt Python instrument updates its own assumed model only.
    if api.name == "python":
        a.adcs.sensors[0].bias[0] += 0.005
        assert first_model.adcs.sensors[0].bias[0] == pytest.approx(0.0051)
        assert third_model.adcs.sensors[0].bias[0] == pytest.approx(0.0001)
        assert loaded.to_inputs()["satellites"][0].adcs.sensors[0].bias[0] == pytest.approx(0.0001)
    models = loaded.configuration["models"]
    for invalid in ([0, False, 2], [0, 0], [0, 0, 1], [0, 2, 2], [0, -1, 2]):
        models["plant_indices"] = invalid
        with pytest.raises(ValueError, match="plant"):
            loaded.to_inputs()
    models["plant_indices"] = [0, 0, 2]
    loaded.satellites["sat_001"].satellite_config["geometry"]["mass"] = 123.
    with pytest.raises(ValueError, match="inconsistent hardware"):
        loaded.to_inputs()
