"""Drawn sensors keep their calibration, hardware selectors and trial records."""

from importlib import import_module
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import GenADCS as g
from GenADCS.backends.python.hardware import ADCSMode, ADCSStateMachine
from GenADCS.backends.python.hardware import OBC_subsystem as obc

IDENTITY = np.array([1.0, 0.0, 0.0, 0.0])
ZERO = np.zeros(3)
BACKENDS = {"Python": "python", "C": "cpp", "Rust": "rust"}


def _gyro(backend: str) -> Any:
    module = import_module(f"GenADCS.backends.{BACKENDS[backend]}.hardware.ADCS_subsystem.sensors")
    model = g.Bias(0.001, drift_rate=0.002, scale_factor_error=0.1)
    return module.Gyroscope(ZERO, IDENTITY, IDENTITY, 1.0, np.eye(3) * 1e-30, model)


def _state() -> g.State:
    return g.State(
        g.AttitudeState(IDENTITY, ZERO),
        g.OrbitalState.from_cartesian([7e6, 0, 0], [0, 7500, 0], 2461000.5),
    )


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("draw", ["empty", "offset", "model", "sequence"])
def test_fleet_command_follows_the_sampled_gyro(backend: str, draw: str, tmp_path: Path) -> None:
    gyro = _gyro(backend)
    command = obc.Telecommand("off", sensors={"*": True, gyro: False})
    machine = obc.StateMachine(
        "run", [obc.Mode("run"), obc.Mode("stop")], [obc.Transition("run", "stop", command)]
    )
    sat = g.Satellite(
        g.SatelliteGeometry(1.0, np.eye(3)),
        g.ADCSSubsystem(sensors=[gyro]),
        obc=obc.OBCSubsystem(state_machine=machine, timeline=[(1.5, "off")]),
    )
    cfg: Any = {}
    if draw == "offset":
        cfg = {0: 0.003}
    if draw in ("model", "sequence"):
        model = g.Bias(0.003, drift_rate=0.004, bounds=(-0.004, 0.1), scale_factor_error=0.2)

        def sequence(_: np.random.Generator) -> list[g.Bias]:
            return [model]

        cfg = {0: model} if draw == "model" else sequence
    ensemble = g.simulate_mc(
        [sat, sat],
        g.Environment(),
        g.DynamicsConfig(forces=[], torques=[]),
        [_state(), _state()],
        g.CoupledSolver(g.CoupledRK4Propagator(0.5), tf=2.0, progress=False),
        [None, g.MCConfig(sensor_biases=cfg)],
        n_runs=1,
        backend=backend,
        max_workers=1,
        resultsformat=g.ResultsFormat(gyroscope_reading=True),
    )
    assert not ensemble.failures, ensemble.failures
    path = tmp_path / "bias.h5"
    ensemble.save(path)
    saved = g.MonteCarloResult.load(path)
    assert saved.parameters == ensemble.parameters
    if draw in ("model", "sequence"):
        assert saved.parameters is not None
        recorded = saved.parameters["run_000"]["sat_001"]["sensor_biases"]
        assert recorded["0" if draw == "model" else 0] == {
            "bias": [0.003],
            "std_bias": [0.0],
            "bounds": [[-0.004], [0.1]],
            "drift_rate": [0.004],
            "scale_factor_error": [0.2],
        }
    for batch in (ensemble, saved.rerun()):
        assert not batch.failures, batch.failures
        for index, member in enumerate(("sat_000", "sat_001")):
            # At rest the noiseless reading follows offset + drift * time.
            start = 0.001 if index == 0 or draw == "empty" else 0.003
            slope = 0.004 if index and draw in ("model", "sequence") else 0.002
            expected = start + slope * np.arange(3) * 0.5
            gyro_data = batch[0].satellites[member].fields["gyroscope_reading"]
            np.testing.assert_allclose(
                gyro_data[:3], np.repeat(expected[:, None], 3, axis=1), rtol=0, atol=1e-12
            )
            assert np.isnan(gyro_data[3:]).all()
    np.testing.assert_array_equal(gyro.bias, np.full(3, 0.001))
    assert command.sensors[gyro] is False


@pytest.mark.parametrize("backend", BACKENDS)
def test_rebind_only_drawn_devices_and_retain_mask_order(backend: str) -> None:
    first, second = _gyro("Python"), _gyro(backend)
    adcs_mode = ADCSMode("watch", sensors={"*": False, first: True, second: True})
    switches = {"*": True, first: False}
    leaf = obc.Mode("camera", bindings={"sensors": switches})
    sat = g.Satellite(
        g.SatelliteGeometry(1.0, np.eye(3)),
        g.ADCSSubsystem(
            sensors=[first, second], state_machine=ADCSStateMachine("watch", [adcs_mode])
        ),
        obc=obc.OBCSubsystem(
            state_machine=obc.StateMachine(
                "run",
                [obc.Mode("run"), obc.Mode("mission", submodes=[leaf])],
                [obc.Transition("run", "mission", obc.After(1.0))],
            )
        ),
    )
    config = g.MCConfig(
        goal=lambda _: g.AngularRateGoal([0.0, 0.01, 0.0]),
        sensor_biases={0: lambda _: 0.05},
    )
    result = g.simulate_mc(
        sat,
        g.Environment(),
        g.DynamicsConfig(forces=[], torques=[]),
        _state(),
        g.CoupledSolver(g.CoupledRK4Propagator(0.5), tf=1.5, progress=False),
        config,
        n_runs=1,
        max_workers=1,
        backend=backend,
        resultsformat=g.ResultsFormat(gyroscope_reading=True),
    )
    assert not result.failures, result.failures
    readings = result[0].satellites["sat_000"].fields["gyroscope_reading"]
    np.testing.assert_allclose(readings[:2, 0], [0.05, 0.051], rtol=0, atol=1e-12)
    assert np.isnan(readings[2:, :3]).all()
    np.testing.assert_allclose(readings[:, 3], [0.001, 0.002, 0.003, 0.004], rtol=0, atol=1e-12)
    assert leaf.bindings["sensors"] == switches
    assert list(adcs_mode.sensors) == ["*", first, second]
