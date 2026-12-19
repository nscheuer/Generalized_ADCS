"""The configuration is stored with HDF5's own groups, datasets and attributes.

References: trees written by hand in the test, files written with ``h5py``
alone, and IEEE-754 bit patterns.
"""

from __future__ import annotations

import json
import math
import struct

import h5py
import numpy as np
import pytest

from GenADCS.backends.shared.simulationresult import MonteCarloResult, SatelliteResult, SimulationResult
from GenADCS.backends.shared.simulationresult.configuration import tree

from .conftest import RUNS, assert_identical

NAN_WITH_PAYLOAD = struct.unpack("<d", bytes.fromhex("0100000000000cff"))[0]
TREE = {
    "none": None, "true": True, "false": False, "int": -3, "seed": 2**64 - 1, "lowest": -2**63,
    "third": 1.0 / 3.0, "inf": math.inf, "minus_zero": -0.0, "nan": NAN_WITH_PAYLOAD, "text": "Čas µ", "empty_text": "",
    "matrix": np.array([[1.0 / 3.0, NAN_WITH_PAYLOAD], [-math.inf, -0.0]]),
    "single": np.array([1.1, 2.2], dtype=np.float32), "no_rows": np.zeros((0, 3)), "scalar": np.array(2.5),
    "flags": np.array([True, False]), "counts": np.array([1, -2], dtype=np.int16),
    "ints": [2, 3, 4], "floats": [0.1, -0.0, math.inf], "bools": [True, False], "names": ["tle 1", "", "é"],
    "nothing": [], "mixed": [1, 2.0, "x", None, {"inner": [np.arange(3)]}, [1, [2.5]]],
    "empty": {}, "nested": {"a": {"b": {"c": 0.1}}},
}


def _bits(value: float) -> bytes:
    return struct.pack("<d", value)


def test_tree_reads_back_with_the_same_types_and_bits(tmp_path) -> None:
    with h5py.File(tmp_path / "tree.h5", "w") as file:
        tree.write_tree(file.create_group("configuration"), TREE)
    with h5py.File(tmp_path / "tree.h5", "r") as file:
        back = tree.read_tree(file["configuration"])
    assert set(back) == set(TREE)
    for key in ("none", "true", "false", "int", "seed", "lowest", "text", "empty_text", "ints", "bools", "names",
                "nothing", "empty"):
        assert back[key] == TREE[key] and type(back[key]) is type(TREE[key]), key
    for key in ("third", "inf", "minus_zero", "nan"):
        assert type(back[key]) is float and _bits(back[key]) == _bits(TREE[key]), key
    for key in ("matrix", "single", "no_rows", "scalar", "flags", "counts"):
        assert back[key].dtype == TREE[key].dtype and back[key].shape == TREE[key].shape, key
        assert back[key].tobytes() == TREE[key].tobytes(), key
    assert [_bits(x) for x in back["floats"]] == [_bits(x) for x in TREE["floats"]]
    assert all(type(x) is int for x in back["ints"]) and all(type(x) is bool for x in back["bools"])
    mixed = back["mixed"]
    assert mixed[:4] == [1, 2.0, "x", None] and [type(x) for x in mixed[:3]] == [int, float, str]
    assert mixed[4]["inner"][0].tolist() == [0, 1, 2] and mixed[5] == [1, [2.5]]
    assert back["nested"] == {"a": {"b": {"c": 0.1}}}
    assert tree.canonical(back) == tree.canonical(TREE)


def test_tree_is_stored_as_native_hdf5_objects(tmp_path) -> None:
    with h5py.File(tmp_path / "tree.h5", "w") as file:
        tree.write_tree(file.create_group("configuration"), TREE)
    with h5py.File(tmp_path / "tree.h5", "r") as file:
        group = file["configuration"]
        assert group.attrs["third"].dtype == np.float64 and group.attrs["int"].dtype == np.int64
        assert group.attrs["seed"].dtype == np.uint64 and group.attrs["true"].dtype == np.bool_
        assert isinstance(group.attrs["none"], h5py.Empty) and group.attrs["text"] == "Čas µ"
        assert isinstance(group["matrix"], h5py.Dataset) and group["matrix"].dtype == np.float64
        assert group["matrix"].shape == (2, 2) and group["single"].dtype == np.float32
        assert group["ints"].dtype == np.int64 and bool(group["ints"].attrs["list"])
        assert isinstance(group["nested/a/b"], h5py.Group) and group["nested/a/b"].attrs["c"] == 0.1
        assert group["mixed"].attrs["list_length"] == 6 and group["mixed/000004/inner/000000"].shape == (3,)


@pytest.mark.parametrize("bad", [
    {"a": {1, 2}}, {"a": (1, 2)}, {"a": np.float64(1.0)}, {"a": np.array(["x"])}, {"a": 2**64},
    {"a/b": 1}, {"list": 1}, {"list_length": 1}, {1: 2}, {"a": [object()]},
])
def test_values_that_cannot_be_stored_raise(bad, tmp_path) -> None:
    with pytest.raises(tree.TreeError):
        tree.check_tree(bad)
    with h5py.File(tmp_path / "bad.h5", "w") as file, pytest.raises(tree.TreeError):
        tree.write_tree(file.create_group("configuration"), bad)


def _strings(node) -> list[str]:
    """Every text attribute below ``node``."""
    found = [value for value in node.attrs.values() if isinstance(value, str)]
    if isinstance(node, h5py.Group):
        for child in node.values():
            found += _strings(child)
    return found


def test_result_file_holds_groups_not_documents(api, tmp_path) -> None:
    sat, env, dynamics, state, solver, fmt = RUNS["coupled_dop853_disturbances"](api)
    result = api.simulate(sat, env, dynamics, state, solver, backend=api.backend, resultsformat=fmt, seed=11)
    path = result.save(tmp_path / "result.h5")
    with h5py.File(path, "r") as file:
        assert file.attrs["schema_version"] == 5
        assert "run_config" not in file.attrs and "satellite_config" not in file["sat_000"].attrs
        run = file["configuration"]
        assert isinstance(run, h5py.Group)
        assert run.attrs["version"] == 4 and run.attrs["seed"] == 11
        assert run.attrs["rerunnable"]
        assert run.attrs["backend"] == api.backend and not run.attrs["constellation"]
        assert set(run) == {
            "environment",
            "dynamics",
            "states",
            "solver",
            "resultsformat",
            "onboard_inputs",
            "estimator_models",
        }
        assert run["onboard_inputs"].attrs["attitude"] == "estimated"
        assert run["environment/magnetic_field"].attrs["name"] == "IGRF14"
        assert run["environment/j_gravity/config/zonal_coefficients"].dtype == np.float64
        propagator = run["solver/config/propagator"]
        assert propagator.attrs["name"] == "CoupledDOP853Propagator"
        assert propagator["config"].attrs["max_step"] == 45.0 and propagator["config/atol"].shape == (16,)
        # The initial state is stored in binary: 1/3 day and 0.3 m are not exact in decimal.
        orbit = run["states/000000/orbit"]
        assert orbit.attrs["julian_date"] == state.orbit.julian_date
        assert orbit["position"][...].tobytes() == np.asarray(state.orbit.position, dtype=float).tobytes()
        hardware = file["sat_000/configuration"]
        assert hardware.attrs["version"] == 1 and hardware["geometry"].attrs["mass"] == 4.0
        assert hardware["geometry/inertia"].shape == (3, 3) and hardware["geometry/inertia"].dtype == np.float64
        assert hardware["reaction_wheels"].attrs["list_length"] == 3
        for text in _strings(file):
            assert not text.lstrip().startswith(("{", "[")), f"a serialized document is stored: {text[:40]!r}"
    loaded = SimulationResult.load(path)
    assert tree.canonical(loaded.configuration) == tree.canonical(result.configuration)
    assert (tree.canonical(loaded.satellites["sat_000"].satellite_config)
            == tree.canonical(result.satellites["sat_000"].satellite_config))
    assert_identical(result, loaded)


def _plain_result() -> SimulationResult:
    sat = SatelliteResult(np.array([0.0, 1.0]), {"satellite_rate": np.zeros((2, 3))}, {"geometry": {"mass": 1.0}})
    return SimulationResult(2460000.5, 1, "Python", {"sat_000": sat})


def test_schema_5_file_without_configuration_still_loads(tmp_path) -> None:
    """A file as the schema-5 writer made it before this change: a JSON attribute per satellite."""
    path = tmp_path / "old.h5"
    with h5py.File(path, "w") as file:
        file.attrs["schema_version"] = 5
        file.attrs["backend"] = "Python"
        file.attrs["N"] = 1
        file.attrs["epoch_jd"] = 2460000.5
        file.attrs["sampling"] = "initial and every Nth full dt interval"
        group = file.create_group("sat_000")
        group.attrs["satellite_config"] = json.dumps({"geometry": {"mass": 2.5, "inertia": [[1.0, 0.0], [0.0, 1.0]]}})
        group.create_dataset("times_s", data=np.array([0.0, 0.5]))
        group.create_dataset("satellite_rate", data=np.ones((2, 3)))
    loaded = SimulationResult.load(path)
    assert loaded.configuration is None and not loaded.rerunnable
    assert loaded.satellites["sat_000"].satellite_config["geometry"]["mass"] == 2.5
    assert loaded.satellites["sat_000"].satellite_rate.tolist() == [[1.0] * 3] * 2
    with pytest.raises(ValueError, match="holds no run configuration"):
        loaded.rerun()
    with pytest.raises(ValueError, match="3.0 pre-release"):
        loaded.satellites["sat_000"].to_satellite()
    # Saved again, it is written in the current form and still loads.
    again = SimulationResult.load(loaded.save(tmp_path / "again.h5"))
    assert again.satellites["sat_000"].satellite_config == loaded.satellites["sat_000"].satellite_config


@pytest.mark.parametrize("version", (4, 6, 7))
def test_other_schema_versions_raise(tmp_path, version) -> None:
    path = _plain_result().save(tmp_path / "result.h5")
    with h5py.File(path, "r+") as file:
        file.attrs["schema_version"] = version
    with pytest.raises(ValueError, match="Unsupported SimulationResult HDF5 schema version"):
        SimulationResult.load(path)


def test_a_result_not_made_by_simulate_saves_without_a_configuration_group(tmp_path) -> None:
    path = _plain_result().save(tmp_path / "plain.h5")
    with h5py.File(path, "r") as file:
        assert file.attrs["schema_version"] == 5 and set(file) == {"sat_000"}
        assert file["sat_000/configuration/geometry"].attrs["mass"] == 1.0
    assert SimulationResult.load(path).configuration is None


def test_configuration_is_not_a_satellite_or_a_field() -> None:
    with pytest.raises(ValueError, match="satellite keys"):
        SimulationResult(2460000.5, 1, "Python", {"configuration": _plain_result().satellites["sat_000"]})
    with pytest.raises(ValueError, match="unknown result field"):
        SatelliteResult(np.array([0.0]), {"configuration": np.zeros((1, 3))}, {})


def test_monte_carlo_files_keep_their_schema_and_each_satellite(api, tmp_path) -> None:
    """Every realized trial retains its own input values and hardware."""
    sat, env, dynamics, state, solver, fmt = RUNS["coupled_rk4_sensors"](api)
    runs = [api.simulate(sat, env, dynamics, state, solver, backend=api.backend, resultsformat=fmt, seed=seed)
            for seed in (1, 2)]
    path = MonteCarloResult.from_runs(runs, seeds=[1, 2]).save(tmp_path / "mc.h5")
    with h5py.File(path, "r") as file:
        assert file.attrs["schema_version"] == 6 and file.attrs["kind"] == "monte_carlo"
        assert set(file) == {"run_000", "run_001"} and set(file["run_000"]) == {"sat_000", "configuration"}
        assert file["run_000/configuration/solver"].id == file["run_001/configuration/solver"].id
        assert file["run_000/sat_000/configuration/geometry"].attrs["mass"] == 4.0
    loaded = MonteCarloResult.load(path)
    assert loaded.seeds == {"run_000": 1, "run_001": 2}
    for original, run in zip(runs, loaded):
        assert_identical(original, run)
        assert run.rerunnable
        assert tree.canonical(run.configuration) == tree.canonical(original.configuration)
        rebuilt = run.satellites["sat_000"].to_satellite()
        assert len(rebuilt.adcs.sensors) == 2 and rebuilt.adcs.N == 2
    with pytest.raises(ValueError, match="Unsupported SimulationResult HDF5 schema version"):
        SimulationResult.load(path)
    assert loaded.rerunnable
    assert_identical(runs[1], loaded[1].rerun())
    replay = loaded.rerun()
    assert replay.seeds == loaded.seeds and replay.runs.keys() == loaded.runs.keys()
    for original, repeated in zip(runs, replay):
        assert_identical(original, repeated)

    # A legacy schema 6 file has satellite data and no per-trial inputs.
    with h5py.File(path, "r+") as file:
        for group in file.values():
            del group["configuration"]
    old = MonteCarloResult.load(path)
    assert not old.rerunnable and not old[0].rerunnable
    assert_identical(runs[0], old[0])
    with pytest.raises(ValueError, match="run_000 has no saved"):
        old.rerun()


def test_different_input_blocks_are_stored_separately(tmp_path) -> None:
    first, second = _plain_result(), _plain_result()
    first.configuration = {"solver": {"value": -0.0}}
    second.configuration = {"solver": {"value": 0.0}}
    path = MonteCarloResult.from_runs([first, second]).save(tmp_path / "distinct.h5")
    loaded = MonteCarloResult.load(path)
    for saved, original in zip(loaded, (first, second)):
        assert tree.canonical(saved.configuration) == tree.canonical(original.configuration)


def test_partial_ensemble_cannot_silently_drop_failed_trials(tmp_path) -> None:
    failures = [{"index": 0, "seed": 4}]
    partial = MonteCarloResult.from_runs([None, _plain_result()], failures=failures)
    loaded = MonteCarloResult.load(partial.save(tmp_path / "partial.h5"))
    assert loaded.failures == failures and set(loaded.runs) == {"run_001"}
    assert not loaded.rerunnable
    with pytest.raises(ValueError, match="failed trials"):
        loaded.rerun()
