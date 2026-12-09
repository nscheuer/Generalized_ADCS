"""SimulationResults stack helpers on hand-made runs with known values."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pytest

from GenADCS import SimulationResults
from GenADCS.backends.shared.plotting.plot import Subplot, plot
from GenADCS.backends.shared.simulationresult import SatelliteResult, SimulationResult

SAMPLES = 3


def _run(k: float, extra: dict | None = None, samples: int = SAMPLES) -> SimulationResult:
    """Run ``k``: every value encodes (run, sample, column) as k*100 + sample*10 + column."""
    def block(width, offset=0):
        return np.array([[k * 100 + s * 10 + offset + c for c in range(width)] for s in range(samples)], float)

    fields = {
        "satellite_rate": block(3),
        "satellite_attitude": block(4, 0.5),
        "satellite_wheel_momenta": block(2, 0.25),
        "estimated_rate": block(3, 0.125),
        "estimated_attitude": block(4, 0.0625),
        "commanded_magnetic_dipole": block(3, 0.75),
        "commanded_wheel_torque": block(2, 0.875),
        **(extra or {}),
    }
    times = np.arange(samples) * 2.0 + k
    return SimulationResult(2461000.5, 2, "Python",
                            {"sat_000": SatelliteResult(times, fields, {"geometry": {"mass": 1.0}})})


def _expected(k, offsets_widths):
    rows = []
    for s in range(SAMPLES):
        row = []
        for offset, width in offsets_widths:
            row += [k * 100 + s * 10 + offset + c for c in range(width)]
        rows.append(row)
    return rows


def test_container_basics_match_022() -> None:
    runs = SimulationResults([_run(1), _run(2)], configs=[{"gain": 1.0}, {"gain": 2.0}], run_ids=[7, 9])
    assert len(runs) == 2 and runs.first() is runs.runs[0] and runs[1] is runs.runs[1]
    assert list(runs) == runs.runs
    assert runs.map("backend") == ["Python", "Python"]
    with pytest.raises(ValueError, match="non-empty list"):
        SimulationResults([])
    with pytest.raises(ValueError, match="one entry per run"):
        SimulationResults([_run(1)], run_ids=[1, 2])


def test_stack_helpers_order_and_values() -> None:
    runs = SimulationResults([_run(1), _run(2)])
    np.testing.assert_array_equal(runs.stack_time(), [[1.0, 3.0, 5.0], [2.0, 4.0, 6.0]])
    state = runs.stack_state()
    assert state.shape == (2, SAMPLES, 3 + 4 + 2)
    for i, k in enumerate((1, 2)):
        # 0.2.2 order: [w, q, h].
        np.testing.assert_array_equal(state[i], _expected(k, [(0, 3), (0.5, 4), (0.25, 2)]))
        np.testing.assert_array_equal(runs.stack_estimated_state()[i], _expected(k, [(0.125, 3), (0.0625, 4)]))
        np.testing.assert_array_equal(runs.stack_control()[i], _expected(k, [(0.75, 3), (0.875, 2)]))
    np.testing.assert_array_equal(runs.stack("satellite_rate")[1], _expected(2, [(0, 3)]))


def test_estimated_state_appends_recorded_bias_fields() -> None:
    bias = {"estimated_sensor_biases": np.full((SAMPLES, 3), 0.5), "estimated_external_torque": np.ones((SAMPLES, 3))}
    runs = SimulationResults([_run(1, bias), _run(2, bias)])
    stacked = runs.stack_estimated_state()
    assert stacked.shape == (2, SAMPLES, 3 + 4 + 3 + 3)
    np.testing.assert_array_equal(stacked[0, :, 7:10], 0.5)
    np.testing.assert_array_equal(stacked[0, :, 10:], 1.0)
    with pytest.raises(ValueError, match="different estimate fields"):
        SimulationResults([_run(1, bias), _run(2)]).stack_estimated_state()


def test_ragged_or_missing_fields_raise() -> None:
    with pytest.raises(ValueError, match="different shapes across runs"):
        SimulationResults([_run(1), _run(2, samples=4)]).stack_state()
    with pytest.raises(ValueError, match="did not record magnetic_field"):
        SimulationResults([_run(1)]).stack("magnetic_field")


def test_save_and_load_round_trip(tmp_path) -> None:
    first = _run(1)
    first.run_config = {"schema": "GenADCS.RunConfig", "version": 1, "seed": 3}
    runs = SimulationResults([first, _run(2)], configs=[{"gain": 1.5}, None], run_ids=[4, 8])
    loaded = SimulationResults.load(runs.save(tmp_path / "study.h5"))
    assert loaded.configs == [{"gain": 1.5}, None] and loaded.run_ids == [4, 8]
    assert loaded.runs[0].run_config == first.run_config and loaded.runs[1].run_config is None
    for before, after in zip(runs, loaded):
        for name, values in before.satellites["sat_000"].fields.items():
            assert values.tobytes() == after.satellites["sat_000"].fields[name].tobytes()
    np.testing.assert_array_equal(loaded.stack_state(), runs.stack_state())
    with pytest.raises(ValueError, match="not a SimulationResults file"):
        SimulationResults.load(first.save(tmp_path / "single.h5"))


def test_plot_accepts_the_container() -> None:
    figure = plot(SimulationResults([_run(1), _run(2)]), Subplot("satellite_rate"), mode="spaghetti")
    assert figure is not None
