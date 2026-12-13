"""The NRLMSISE-00 entry must preserve the solar and geomagnetic inputs."""

import json

import numpy as np
import pytest

from GenADCS.backends.shared.runconfig import RunConfig, codecs

from .conftest import cartesian_state, load_backend, satellite

STORM = (223.4, 177.1, 271.0)
PREVIOUS = (233.2, 176.2, 105.0)
START = 2460440.5
EPOCH = START + 1.0
POSITION = np.array([6778137.0, 0.0, 0.0])


def _record(api):
    return api.env.SpaceWeather.from_arrays(
        START, [233.2, 223.4], [176.2, 177.1], [105.0, 271.0], estimated=[True, False],
    )


def test_default_and_explicit_indices(api):
    legacy = {"kind": "builtin", "name": "NRLMSISE00", "config": {}}
    default = codecs.decode_model(legacy, "atmosphere", api.backend)
    assert codecs.encode_model(default, "atmosphere") == legacy

    pinned = dict(legacy, config={"f107": 223.4, "f107a": 177.1, "ap": 0.0})
    if not hasattr(api.env, "SpaceWeather"):
        # Before the space-weather merge a non-default entry must fail loudly.
        with pytest.raises(TypeError):
            codecs.decode_model(pinned, "atmosphere", api.backend)
        return
    restored = codecs.decode_model(pinned, "atmosphere", api.backend)
    assert tuple(restored.indices(EPOCH)) == (223.4, 177.1, 0.0)
    assert codecs.encode_model(restored, "atmosphere") == pinned


@pytest.mark.parametrize("target", ["python", "cpp", "rust"])
@pytest.mark.parametrize("source", ["fixed", "recorded", "partial"])
def test_weather_survives_run_config(api, target, source):
    if not hasattr(api.env, "SpaceWeather"):
        pytest.skip("requires the recorded atmosphere from #333")
    model = api.env.NRLMSISE00
    if source == "fixed":
        atmosphere = model(f107=223.4, f107a=177.1, ap=271.0)
    else:
        atmosphere = model(space_weather=_record(api), ap=0.0 if source == "partial" else None)
    environment = api.env.Environment(atmosphere=atmosphere)
    dynamics = api.config.DynamicsConfig()
    solver = api.solver.CoupledSolver(api.propagation.CoupledRK4Propagator(0.25), tf=2.0)
    original = RunConfig.from_objects(satellite(api), environment, dynamics, cartesian_state(api), solver, api.backend)
    text = original.to_json()
    restored = RunConfig.from_json(text, backend=load_backend(target).backend).environment.atmosphere
    if source != "fixed":
        np.testing.assert_array_equal(restored.space_weather.estimated, [True, False])
        record = json.loads(text)["environment"]["atmosphere"]["config"]["space_weather"]
        assert record == {
            "start_jd": START, "f107": [233.2, 223.4], "f107a": [176.2, 177.1],
            "ap": [105.0, 271.0], "estimated": [True, False],
        }
    for jd, daily in ((EPOCH, STORM), (START + 0.5, PREVIOUS)):
        expected = STORM if source == "fixed" else daily
        if source == "partial":
            expected = (*expected[:2], 0.0)
        assert tuple(restored.indices(jd)) == expected
        if jd == EPOCH:
            expected_density = atmosphere.density(POSITION, jd)
            assert restored.density(POSITION, jd) == pytest.approx(expected_density, rel=1e-11, abs=0.0)


def test_weather_hdf5_drag_replay(api, tmp_path):
    if not hasattr(api.env, "SpaceWeather"):
        pytest.skip("requires the recorded atmosphere from #333")
    atmosphere = api.env.NRLMSISE00(space_weather=_record(api))
    env = api.env.Environment(atmosphere=atmosphere, magnetic_field=api.env.IGRF14())
    sat = satellite(api, sensors=False)
    initial = cartesian_state(api)
    state = api.state.State(
        initial.attitude,
        api.state.OrbitalState.from_cartesian(POSITION, [0.0, -6400.0, 4212.6], EPOCH),
        initial.internal,
    )
    dynamics = api.config.DynamicsConfig(forces=[api.dynamics.ProjectedAreaDragForceModel(sat.geometry)])
    solver = api.solver.CoupledSolver(api.propagation.CoupledRK4Propagator(1.0), tf=10.0, progress=False)
    fmt = api.ResultsFormat(satellite_position=True, satellite_velocity=True)
    result = api.simulate(sat, env, dynamics, state, solver, backend=api.backend, resultsformat=fmt)
    config = RunConfig.from_result(result.save(tmp_path / "storm.h5"))
    replay = config.simulate().satellites["sat_000"]
    original = result.satellites["sat_000"]
    quiet = api.env.Environment(atmosphere=api.env.NRLMSISE00(), magnetic_field=api.env.IGRF14())
    fallback = api.simulate(sat, quiet, dynamics, state, solver, backend=api.backend, resultsformat=fmt)
    difference = original.fields["satellite_position"] - fallback.satellites["sat_000"].fields["satellite_position"]
    assert np.max(np.abs(difference)) > 1e-4
    for name in ("satellite_position", "satellite_velocity"):
        np.testing.assert_array_equal(replay.fields[name], original.fields[name])
    assert tuple(config.environment.atmosphere.indices(EPOCH)) == STORM
