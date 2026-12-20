"""Bias estimates use the filter model for identity and the plant for truth."""

from pathlib import Path
from typing import Any

import numpy as np
import pytest
from matplotlib.figure import Figure

import GenADCS as g
from GenADCS.backends.python.bias.linear_drift import LinearDrift
from GenADCS.backends.shared.plotting import EstimatedBiasPlot
from GenADCS.backends.shared.simulationresult import SatelliteResult

IDENTITY = np.array([1.0, 0.0, 0.0, 0.0])
ZERO = np.zeros(3)


def _satellite(*, bias: float = 2e-3, estimate_gyro: bool = True) -> g.Satellite:
    gyro = g.Gyroscope(
        ZERO, IDENTITY, IDENTITY, 5.0, 1e-6 * np.eye(3), np.full(3, bias), estimate_gyro
    )
    mag = g.Magnetometer(
        ZERO, IDENTITY, IDENTITY, 1e-3, 1e-14 * np.eye(3), LinearDrift(1e-7), not estimate_gyro
    )
    return g.Satellite(
        g.SatelliteGeometry(4.0, np.diag([0.04, 0.05, 0.03])),
        g.ADCSSubsystem(
            sensors=[gyro, mag],
            estimator=g.AugmentedAttitudeMEKF(IDENTITY, ZERO, 1e-4 * np.eye(9), 1e-8),
            N=1,
        ),
    )


def _run(
    plant: g.Satellite,
    model: g.Satellite | list[g.Satellite | None] | None,
    *,
    record: bool = True,
    overrides: list[Any] | None = None,
) -> g.SimulationResult:
    state = g.State(
        g.AttitudeState(IDENTITY, ZERO),
        g.OrbitalState.from_cartesian([7e6, 0, 0], [0, 7500, 0], 2461000.5),
    )
    shared: dict[str, Any] = {
        "environment": g.Environment(magnetic_field=g.IGRF14()),
        "dynamics": g.DynamicsConfig(forces=[], torques=[]),
        "solver": g.CoupledSolver(g.CoupledRK4Propagator(0.5), tf=1.0, progress=False),
        "resultsformat": g.ResultsFormat(estimated_sensor_biases=True, sensor_biases=record),
        "onboard_inputs": g.OnboardInputs(orbit="ideal"),
        "seed": 11,
    }
    if isinstance(model, list):
        return g.simulate_constellation(
            plant, states=[state, state], model_satellites=model, **shared
        )
    if overrides is not None:
        shared["estimator_models"] = overrides
    return g.simulate(plant, state=state, model_satellite=model, **shared)


def _drawn(
    result: g.SimulationResult, satellite: str = "sat_000", *, ylabel: str = "Bias [rad/s]"
) -> dict[str, np.ndarray]:
    axes = Figure().subplots()
    estimated: Any = EstimatedBiasPlot(satellite=satellite)
    estimated.draw(axes, [result], "single")
    assert axes.get_ylabel() == ylabel
    return {str(line.get_label()): np.asarray(line.get_ydata()) for line in axes.lines}


@pytest.mark.parametrize("record", [True, False])
def test_plot_uses_model_flags_and_plant_bias(record: bool) -> None:
    # Same number of states but different sensors and units.
    plant = _satellite(estimate_gyro=False)
    model = _satellite(bias=0.0)
    run = _run(plant, model, record=record)
    lines = _drawn(run)
    for i, axis in enumerate("xyz"):
        estimate = run.satellites["sat_000"].fields["estimated_sensor_biases"][:, i]
        np.testing.assert_array_equal(lines[f"Gyroscope {axis} (est)"], estimate)
        np.testing.assert_array_equal(lines[f"Gyroscope {axis} (real)"], 2e-3)


def test_plot_selects_the_member_model_and_bias_history() -> None:
    plant = _satellite()
    model = _satellite(estimate_gyro=False)
    run = _run(plant, [None, model])
    lines = _drawn(run, "sat_001", ylabel="Bias [T]")
    recorded = run.satellites["sat_001"].fields["sensor_biases"]
    np.testing.assert_array_equal(lines["Magnetometer x (real)"], recorded[:, 3])


def test_default_calibration_after_save_and_load(tmp_path: Path) -> None:
    run = _run(_satellite(), None)
    loaded = g.SimulationResult.load(run.save(tmp_path / "ordinary.h5"))
    lines = _drawn(loaded)
    np.testing.assert_array_equal(lines["Gyroscope x (real)"], 2e-3)


GENERIC = [f"estimated_sensor_biases {i} (est)" for i in range(3)]
GYRO_COLUMNS = [{"sensor": 0, "kind": "Gyroscope", "axis": axis} for axis in "xyz"]


def _old(run: g.SimulationResult) -> g.SimulationResult:
    """The run as a file written before the column record existed holds it."""
    for satellite in run.satellites.values():
        satellite.estimated_bias_sensors = None
    return run


def test_run_records_the_model_sensor_of_each_column() -> None:
    # The plant estimates the magnetometer bias, the filter model the gyroscope bias.
    run = _run(_satellite(estimate_gyro=False), _satellite(estimate_gyro=True))
    assert run.satellites["sat_000"].estimated_bias_sensors == GYRO_COLUMNS
    fleet = _run(_satellite(), [None, _satellite(estimate_gyro=False)])
    assert fleet.satellites["sat_000"].estimated_bias_sensors == GYRO_COLUMNS
    assert fleet.satellites["sat_001"].estimated_bias_sensors == [
        {"sensor": 1, "kind": "Magnetometer", "axis": axis} for axis in "xyz"
    ]


def test_column_record_survives_save_and_load(tmp_path: Path) -> None:
    run = _run(_satellite(estimate_gyro=False), _satellite(estimate_gyro=True))
    loaded = g.SimulationResult.load(run.save(tmp_path / "columns.h5"))
    assert loaded.satellites["sat_000"].estimated_bias_sensors == GYRO_COLUMNS


@pytest.mark.parametrize(
    "configuration", [None, {"estimator_models": {}}], ids=["none", "no_model_record"]
)
def test_missing_model_record_uses_the_column_record(
    configuration: dict[str, Any] | None,
) -> None:
    # The plant estimates the magnetometer bias, the filter model the gyroscope bias.
    # The column record names the model's gyroscope; the plant supplies its bias.
    run = _run(_satellite(estimate_gyro=False), _satellite(estimate_gyro=True))
    run.configuration = configuration
    lines = _drawn(run)
    for i, axis in enumerate("xyz"):
        estimate = run.satellites["sat_000"].fields["estimated_sensor_biases"][:, i]
        np.testing.assert_array_equal(lines[f"Gyroscope {axis} (est)"], estimate)
        np.testing.assert_array_equal(lines[f"Gyroscope {axis} (real)"], 2e-3)


@pytest.mark.parametrize(
    "configuration", [None, {"estimator_models": {}}], ids=["none", "no_model_record"]
)
def test_missing_model_record_does_not_guess_from_plant_flags(
    configuration: dict[str, Any] | None,
) -> None:
    # Both sensors have three columns, so a guess from the plant flags would pass the width check.
    run = _old(_run(_satellite(estimate_gyro=False), _satellite(estimate_gyro=True)))
    run.configuration = configuration
    with pytest.warns(UserWarning, match="cannot identify estimated bias columns"):
        lines = _drawn(run, ylabel="Bias")
    assert list(lines) == GENERIC


def _without_configuration(path: Path, *, drop_record: bool = False) -> g.SimulationResult:
    import h5py  # pyright: ignore[reportMissingTypeStubs]

    from GenADCS.backends.shared.simulationresult.simulationresult import (
        BIAS_SENSOR_ATTRIBUTES,
        CONFIGURATION_GROUP,
    )

    with h5py.File(path, "a") as file:
        del file[CONFIGURATION_GROUP]
        if drop_record:
            for name in BIAS_SENSOR_ATTRIBUTES:
                del file["sat_000/estimated_sensor_biases"].attrs[name]
    loaded = g.SimulationResult.load(path)
    assert loaded.configuration is None
    return loaded


def test_saved_file_without_configuration_group(tmp_path: Path) -> None:
    run = _run(_satellite(estimate_gyro=False), _satellite(estimate_gyro=True))
    loaded = _without_configuration(run.save(tmp_path / "no_configuration.h5"))
    lines = _drawn(loaded)
    recorded = loaded.satellites["sat_000"].fields["sensor_biases"]
    for i, axis in enumerate("xyz"):
        np.testing.assert_array_equal(lines[f"Gyroscope {axis} (real)"], recorded[:, i])


def test_saved_file_without_configuration_or_bias_history(tmp_path: Path) -> None:
    run = _run(_satellite(), None, record=False)
    lines = _drawn(_without_configuration(run.save(tmp_path / "constant.h5")))
    np.testing.assert_array_equal(lines["Gyroscope z (real)"], 2e-3)


def test_old_file_without_configuration_or_column_record(tmp_path: Path) -> None:
    path = _run(_satellite(), None).save(tmp_path / "old.h5")
    loaded = _without_configuration(path, drop_record=True)
    assert loaded.satellites["sat_000"].estimated_bias_sensors is None
    with pytest.warns(UserWarning, match="cannot identify estimated bias columns"):
        lines = _drawn(loaded, ylabel="Bias")
    assert list(lines) == GENERIC


MALFORMED: dict[str, Any] = {
    "empty": [],
    "not_a_list": {"sensor": 0, "kind": "Gyroscope", "axis": "x"},
    "missing_axis": [{"sensor": 0, "kind": "Gyroscope"}] * 3,
    "extra_key": [{**column, "unit": "rad/s"} for column in GYRO_COLUMNS],
    "wrong_axes": [{**column, "axis": "x"} for column in GYRO_COLUMNS],
    "unknown_kind": [{**column, "kind": "StarTracker"} for column in GYRO_COLUMNS],
    "bool_index": [{**column, "sensor": False} for column in GYRO_COLUMNS],
    "negative_index": [{**column, "sensor": -1} for column in GYRO_COLUMNS],
    "index_out_of_range": [{**column, "sensor": 5} for column in GYRO_COLUMNS],
    "other_saved_sensor": [{**column, "sensor": 1} for column in GYRO_COLUMNS],
    "too_wide": GYRO_COLUMNS + [{"sensor": 1, "kind": "Magnetometer", "axis": a} for a in "xyz"],
}


@pytest.mark.parametrize("damage", list(MALFORMED))
def test_malformed_column_record_shows_estimates_only(tmp_path: Path, damage: str) -> None:
    loaded = _without_configuration(_run(_satellite(), None).save(tmp_path / "malformed.h5"))
    loaded.satellites["sat_000"].estimated_bias_sensors = MALFORMED[damage]
    with pytest.warns(UserWarning, match="cannot identify estimated bias columns"):
        lines = _drawn(loaded, ylabel="Bias")
    assert list(lines) == GENERIC


@pytest.mark.parametrize("damage", ["one_missing", "lengths_differ", "float_index", "scalar"])
def test_malformed_column_attributes_load_without_record(tmp_path: Path, damage: str) -> None:
    import h5py  # pyright: ignore[reportMissingTypeStubs]

    path = _run(_satellite(), None).save(tmp_path / "attributes.h5")
    with h5py.File(path, "a") as file:
        attrs = file["sat_000/estimated_sensor_biases"].attrs
        if damage == "one_missing":
            del attrs["column_axis"]
        elif damage == "lengths_differ":
            attrs["column_kind"] = ["Gyroscope", "Gyroscope"]
        elif damage == "float_index":
            attrs["column_sensor"] = np.zeros(3)
        else:
            attrs["column_sensor"] = 0
    loaded = _without_configuration(path)
    assert loaded.satellites["sat_000"].estimated_bias_sensors is None
    with pytest.warns(UserWarning, match="cannot identify estimated bias columns"):
        lines = _drawn(loaded, ylabel="Bias")
    assert list(lines) == GENERIC


def test_malformed_record_is_not_saved(tmp_path: Path) -> None:
    run = _run(_satellite(), None)
    run.satellites["sat_000"].estimated_bias_sensors = MALFORMED["wrong_axes"]
    loaded = g.SimulationResult.load(run.save(tmp_path / "unsaved.h5"))
    assert loaded.satellites["sat_000"].estimated_bias_sensors is None


def test_partial_configuration_without_model_uses_saved_flags() -> None:
    import warnings

    run = _old(_run(_satellite(), None))
    assert run.configuration is not None
    del run.configuration["solver"]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        lines = _drawn(run)
    np.testing.assert_array_equal(lines["Gyroscope x (real)"], 2e-3)


def test_partial_configuration_with_other_model_shows_estimates_only() -> None:
    # The plant estimates the magnetometer bias, the filter model the gyroscope bias.
    run = _old(_run(_satellite(estimate_gyro=False), _satellite(bias=0.0)))
    assert run.configuration is not None
    del run.configuration["solver"]
    with pytest.warns(UserWarning, match="model satellite was not saved"):
        lines = _drawn(run, ylabel="Bias")
    assert list(lines) == GENERIC


@pytest.mark.parametrize("damage", ["no_rows", "wrong_kind"])
def test_damaged_override_rows_show_estimates_only(damage: str) -> None:
    # A per-filter override selects the gyroscope model. Without an intact row for
    # that filter, the saved plant's magnetometer flag must not be used instead.
    plant = _satellite(estimate_gyro=False)
    model = _satellite(estimate_gyro=True)
    run = _old(_run(plant, None, overrides=[(plant.adcs.estimator, model)]))
    assert "Gyroscope x (real)" in _drawn(run)
    assert run.configuration is not None
    members = run.configuration["estimator_models"]["members"]
    if damage == "no_rows":
        members[0] = []
    else:
        members[0] = [{**members[0][0], "kind": "AttitudeMEKF", "model": None}]
        members[0][0].pop("inherit", None)
    with pytest.warns(UserWarning, match="model satellite was not recorded"):
        lines = _drawn(run, ylabel="Bias")
    assert list(lines) == GENERIC


def test_single_column_axis_survives_save_and_load(tmp_path: Path) -> None:
    columns = [{"sensor": 0, "kind": "Gyroscope", "axis": axis} for axis in "xyz"] + [
        {"sensor": 3, "kind": "CoarseSunSensor", "axis": None}
    ]
    satellite = SatelliteResult(np.arange(2.0), {"estimated_sensor_biases": np.zeros((2, 4))}, {})
    satellite.estimated_bias_sensors = columns
    run = g.SimulationResult(2461000.5, 1, "Python", {"sat_000": satellite})
    loaded = g.SimulationResult.load(run.save(tmp_path / "axes.h5"))
    assert loaded.satellites["sat_000"].estimated_bias_sensors == columns
