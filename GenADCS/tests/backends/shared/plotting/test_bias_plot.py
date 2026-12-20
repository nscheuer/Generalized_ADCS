"""Bias estimates use the filter model for identity and the plant for truth."""

from pathlib import Path
from typing import Any

import numpy as np
import pytest
from matplotlib.figure import Figure

import GenADCS as g
from GenADCS.backends.python.bias.linear_drift import LinearDrift
from GenADCS.backends.shared.plotting import EstimatedBiasPlot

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


@pytest.mark.parametrize(
    "configuration", [None, {"estimator_models": {}}], ids=["none", "no_model_record"]
)
def test_missing_model_record_does_not_guess_from_plant_flags(
    configuration: dict[str, Any] | None,
) -> None:
    # The plant estimates the magnetometer bias, the filter model the gyroscope bias.
    # Both have three columns, so a guess from the plant flags would pass the width check.
    run = _run(_satellite(estimate_gyro=False), _satellite(estimate_gyro=True))
    run.configuration = configuration
    with pytest.warns(UserWarning, match="cannot identify estimated bias columns"):
        lines = _drawn(run, ylabel="Bias")
    assert list(lines) == GENERIC


def test_saved_file_without_configuration_group(tmp_path: Path) -> None:
    import h5py  # pyright: ignore[reportMissingTypeStubs]

    from GenADCS.backends.shared.simulationresult.simulationresult import CONFIGURATION_GROUP

    path = _run(_satellite(), None).save(tmp_path / "no_configuration.h5")
    with h5py.File(path, "a") as file:
        del file[CONFIGURATION_GROUP]
    loaded = g.SimulationResult.load(path)
    assert loaded.configuration is None
    with pytest.warns(UserWarning, match="cannot identify estimated bias columns"):
        lines = _drawn(loaded, ylabel="Bias")
    assert list(lines) == GENERIC


def test_partial_configuration_without_model_uses_saved_flags() -> None:
    import warnings

    run = _run(_satellite(), None)
    assert run.configuration is not None
    del run.configuration["solver"]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        lines = _drawn(run)
    np.testing.assert_array_equal(lines["Gyroscope x (real)"], 2e-3)


def test_partial_configuration_with_other_model_shows_estimates_only() -> None:
    # The plant estimates the magnetometer bias, the filter model the gyroscope bias.
    run = _run(_satellite(estimate_gyro=False), _satellite(bias=0.0))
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
    run = _run(plant, None, overrides=[(plant.adcs.estimator, model)])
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
