"""SimulationResult HDF5 schema version and file markers, against files written by hand with h5py."""

from __future__ import annotations

import json

import h5py
import numpy as np
import pytest

from GenADCS.backends.shared.simulationresult import SimulationResult, SimulationResults

SATELLITE_CONFIG = {"geometry": {"mass": 1.0}}


def _write(path, version, run_config=None):
    with h5py.File(path, "w") as file:
        file.attrs["schema_version"] = version
        file.attrs["backend"] = "Rust"
        file.attrs["N"] = 2
        file.attrs["epoch_jd"] = 2461000.5
        if run_config is not None:
            file.attrs["run_config"] = json.dumps(run_config)
        group = file.create_group("sat_000")
        group.attrs["satellite_config"] = json.dumps(SATELLITE_CONFIG)
        group.create_dataset("times_s", data=np.array([0.0, 1.0]))
        group.create_dataset("satellite_rate", data=np.array([[0.0, 0.1, -0.2], [1.0, 2.0, 3.0]]))
    return path


def test_schema_5_file_loads_without_a_run_config(tmp_path) -> None:
    result = SimulationResult.load(_write(tmp_path / "v5.h5", 5))
    assert result.run_config is None
    assert (result.backend, result.N, result.epoch_jd) == ("Rust", 2, 2461000.5)
    np.testing.assert_array_equal(result.satellites["sat_000"].satellite_rate, [[0.0, 0.1, -0.2], [1.0, 2.0, 3.0]])


def test_schema_5_file_loads_its_optional_run_config(tmp_path) -> None:
    document = {"schema": "GenADCS.RunConfig", "version": 1, "seed": 4}
    result = SimulationResult.load(_write(tmp_path / "v5.h5", 5, document))
    assert result.run_config == document


@pytest.mark.parametrize("version", (4, 6, 7))
def test_other_schema_versions_raise(tmp_path, version) -> None:
    with pytest.raises(ValueError, match=rf"Unsupported SimulationResult HDF5 schema version {version}"):
        SimulationResult.load(_write(tmp_path / "bad.h5", version))


def test_save_writes_schema_5_and_the_run_config_as_an_attribute(tmp_path) -> None:
    result = SimulationResult.load(_write(tmp_path / "v5.h5", 5))
    plain = result.save(tmp_path / "plain.h5")
    with h5py.File(plain, "r") as file:
        assert file.attrs["schema_version"] == 5
        assert "run_config" not in file.attrs
    result.run_config = {"schema": "GenADCS.RunConfig", "version": 1, "x": [-0.0, 1e-300]}
    path = result.save(tmp_path / "out.h5")
    with h5py.File(path, "r") as file:
        assert file.attrs["schema_version"] == 5
        assert json.loads(file.attrs["run_config"]) == result.run_config
        # Schema-5 readers take every root group for a satellite, so the
        # run configuration must not add one.
        assert set(file) == {"sat_000"}
    assert str(SimulationResult.load(path).run_config["x"][0]) == "-0.0"


def test_a_simulation_results_file_is_refused_with_a_pointer(tmp_path) -> None:
    path = tmp_path / "runs.h5"
    with h5py.File(path, "w") as file:
        file.attrs["schema_version"] = 5
        file.attrs["layout"] = "SimulationResults"
        file.create_group("run_000")
    with pytest.raises(ValueError, match="use SimulationResults.load"):
        SimulationResult.load(path)


def test_a_monte_carlo_file_is_refused_by_both_loaders(tmp_path) -> None:
    """Schema 6 with ``kind = "monte_carlo"`` is another container's file."""
    path = tmp_path / "ensemble.h5"
    with h5py.File(path, "w") as file:
        file.attrs["schema_version"] = 6
        file.attrs["kind"] = "monte_carlo"
        file.create_group("run_000")
    for loader in (SimulationResult.load, SimulationResults.load):
        with pytest.raises(ValueError, match="Unsupported SimulationResult HDF5 schema version 6"):
            loader(path)


def test_simulation_results_file_markers(tmp_path) -> None:
    run = SimulationResult.load(_write(tmp_path / "v5.h5", 5))
    with h5py.File(SimulationResults([run, run]).save(tmp_path / "runs.h5"), "r") as file:
        assert file.attrs["schema_version"] == 5
        assert file.attrs["layout"] == "SimulationResults"
        assert "kind" not in file.attrs
        assert sorted(file) == ["run_000", "run_001"]
