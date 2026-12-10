"""Tests for MonteCarloResult structure, exports, and HDF5 persistence."""

import numpy as np
import pytest

import GenADCS
from GenADCS import MonteCarloResult, SimulationResult
from GenADCS.backends.shared.simulationresult import SatelliteResult
from GenADCS.backends import cpp as cpp_backend
from GenADCS.backends import python as py_backend
from GenADCS.backends import rust as rust_backend
from GenADCS.backends import shared as shared_backend


def _make_sat_result(seed_offset: float = 0.0) -> SatelliteResult:
    times = np.array([0.0, 0.5, 1.0])
    fields = {
        "satellite_attitude": np.tile([1.0, 0.0, 0.0, 0.0], (3, 1)),
        "satellite_rate": np.full((3, 3), 0.01 + seed_offset),
    }
    sat_config = {"geometry": {"mass": 10.0 + seed_offset, "inertia": [[0.2, 0.0, 0.0], [0.0, 0.2, 0.0], [0.0, 0.0, 0.1]]}}
    return SatelliteResult(times_s=times, fields=fields, satellite_config=sat_config)


def _make_sim_result(n_sats: int = 2, offset: float = 0.0, backend: str = "Python") -> SimulationResult:
    sats = {f"sat_{i:03d}": _make_sat_result(offset + 0.1 * i) for i in range(n_sats)}
    return SimulationResult(epoch_jd=2460000.5, N=1, backend=backend, satellites=sats)


def test_exports_across_backends() -> None:
    assert GenADCS.MonteCarloResult is MonteCarloResult
    assert py_backend.MonteCarloResult is MonteCarloResult
    assert cpp_backend.MonteCarloResult is MonteCarloResult
    assert rust_backend.MonteCarloResult is MonteCarloResult
    assert shared_backend.MonteCarloResult is MonteCarloResult


def test_from_runs_constellation_and_accessors() -> None:
    runs = [_make_sim_result(n_sats=3, offset=float(r)) for r in range(4)]
    seeds = [10, 20, 30, 40]
    params = [{"mass": 10.0 + r} for r in range(4)]

    mc = MonteCarloResult.from_runs(runs, seeds=seeds, parameters=params)

    assert len(mc) == 4
    assert mc.backend == "Python"
    assert mc.N == 1
    assert mc.epoch_jd == pytest.approx(2460000.5)
    assert list(mc.runs.keys()) == ["run_000", "run_001", "run_002", "run_003"]
    assert mc[0] is runs[0]
    assert mc["run_002"] is runs[2]
    assert list(mc) == runs

    sat_1_across_runs = mc.satellite("sat_001")
    assert len(sat_1_across_runs) == 4
    assert all(isinstance(s, SatelliteResult) for s in sat_1_across_runs)
    assert sat_1_across_runs[2].satellite_config["geometry"]["mass"] == pytest.approx(12.1)


def test_validation_errors() -> None:
    run = _make_sim_result()
    with pytest.raises(ValueError, match="nonempty"):
        MonteCarloResult(runs={})
    with pytest.raises(ValueError, match="run_000"):
        MonteCarloResult(runs={"bad_key": run})
    with pytest.raises(TypeError, match="SimulationResult"):
        MonteCarloResult(runs={"run_000": "not a result"})  # type: ignore[dict-item]
    with pytest.raises(ValueError, match="seeds keys"):
        MonteCarloResult(runs={"run_000": run}, seeds={"run_001": 1})
    with pytest.raises(ValueError, match="parameters keys"):
        MonteCarloResult(runs={"run_000": run}, parameters={"run_001": {}})


def test_hdf5_roundtrip_and_schema_isolation(tmp_path) -> None:
    runs = [_make_sim_result(n_sats=2, offset=float(r), backend="Rust") for r in range(3)]
    mc = MonteCarloResult.from_runs(
        runs,
        seeds=[100, 200, 300],
        parameters=[{"mass": 10.0 + r, "tag": f"r{r}"} for r in range(3)],
    )

    mc_path = tmp_path / "mc_constellation.h5"
    mc.save(mc_path)
    loaded = MonteCarloResult.load(mc_path)

    assert len(loaded) == 3
    assert loaded.seeds == {"run_000": 100, "run_001": 200, "run_002": 300}
    assert loaded.parameters == {
        "run_000": {"mass": 10.0, "tag": "r0"},
        "run_001": {"mass": 11.0, "tag": "r1"},
        "run_002": {"mass": 12.0, "tag": "r2"},
    }
    for r in range(3):
        key = f"run_{r:03d}"
        assert loaded[key].backend == "Rust"
        assert set(loaded[key].satellites) == {"sat_000", "sat_001"}
        np.testing.assert_allclose(
            loaded[key].satellites["sat_001"].satellite_rate,
            mc[key].satellites["sat_001"].satellite_rate,
        )

    # Single-run HDF5 remains schema v5 and cannot be loaded as MonteCarloResult
    single_path = tmp_path / "single.h5"
    runs[0].save(single_path)
    loaded_single = SimulationResult.load(single_path)
    assert set(loaded_single.satellites) == {"sat_000", "sat_001"}

    with pytest.raises(ValueError, match="SimulationResult"):
        SimulationResult.load(mc_path)
    with pytest.raises(ValueError, match="MonteCarloResult"):
        MonteCarloResult.load(single_path)
