"""Wheel encoder configuration, replay and independent Monte Carlo draws."""

from importlib import import_module
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import pytest

from GenADCS import Bias, DynamicsConfig, RandomWalkBias, WheelSpeedSensor
from GenADCS.backends.shared.montecarlo_model import custom_inputs
from GenADCS.backends.shared.simulationresult import SatelliteResult, SimulationResult
from GenADCS.backends.shared.simulationresult.configuration import satellite_codec
from GenADCS.backends.shared.wheel_speed import speed_config


def _wheel(api: ModuleType, sensor: Any = None, enabled: bool = True) -> Any:
    return api.ReactionWheel(
        (0, 0, 0), (0, 0, 1), 0.125, 0.25, 0.5, enabled=enabled, speed_sensor=sensor
    )


def _satellite(api: ModuleType, wheel: Any) -> Any:
    hw = import_module(api.__name__.rsplit(".", 1)[0])
    return hw.Satellite(
        hw.SatelliteGeometry(2.0, np.eye(3), [], np.zeros(3)),
        api.ADCSSubsystem(reaction_wheels=[wheel]),
    )


def _biases(api: ModuleType) -> ModuleType:
    return import_module(api.__name__.rsplit(".hardware", 1)[0] + ".bias")


def test_scalar_encoder_biases_and_independent_motor_enable(adcs_api: ModuleType) -> None:
    """Variance is converted once, while the walk's diffusion stays in rad/s per sqrt(s)."""
    assert adcs_api.WheelSpeedSensor is WheelSpeedSensor
    models = _biases(adcs_api)
    sensors = [
        WheelSpeedSensor(noise=0.25, bias=models.RandomWalkBias(0.1, -0.2), resolution=0.125),
        WheelSpeedSensor(bias=models.LinearDrift(-0.01, 0.02), enabled=False),
        WheelSpeedSensor(bias=models.ScaleFactorError(0.25)),
        WheelSpeedSensor(bias=-0.125),
    ]
    wheels = [_wheel(adcs_api, sensor, enabled=i != 0) for i, sensor in enumerate(sensors)]
    assert all(w.bias == 0.0 and w.noise == 0.0 for w in wheels)
    packed = speed_config(wheels)
    assert packed.flags.c_contiguous
    np.testing.assert_array_equal(
        packed[:, :8],
        [
            [0.125, 1, -0.2, 0, 0.1, 0.5, 0.125, 0],
            [0.125, 0, 0.02, -0.01, 0, 0, 0, 0],
            [0.125, 1, 0, 0, 0, 0, 0, 0.25],
            [0.125, 1, -0.125, 0, 0, 0, 0, 0],
        ],
    )
    assert np.all(np.isneginf(packed[:, 8]))
    assert np.all(np.isposinf(packed[:, 9]))
    wheels[0].speed_sensor.bias = 0.5
    assert packed[0, 2] == -0.2
    assert speed_config(wheels)[0, 2] == 0.5


def test_encoder_templates_are_independent_on_construction_and_assignment(
    adcs_api: ModuleType,
) -> None:
    template = WheelSpeedSensor(bias=RandomWalkBias(0.04, 0.01))
    a = _wheel(adcs_api, template)
    b = _wheel(adcs_api, template)
    a.speed_sensor.bias = 0.4
    assert b.speed_sensor.bias == template.bias == 0.01
    b.speed_sensor = a.speed_sensor
    a.speed_sensor.bias_model.std_bias[0] = 0.5
    assert b.speed_sensor.bias_model.std_bias[0] == 0.04
    assert template.bias_model.std_bias[0] == 0.04
    with pytest.raises(TypeError, match="speed_sensor"):
        a.speed_sensor = "measured"
    assert speed_config([a])[0, 2] == 0.4


def test_encoder_round_trip(adcs_api: ModuleType, tmp_path: Path) -> None:
    model = _biases(adcs_api).Bias(
        0.05, 0.25, (-1.0, 0.8), drift_rate=0.03, scale_factor_error=-0.01
    )
    sensor = WheelSpeedSensor(noise=0.0625, bias=model, resolution=0.125)
    sensor.bias = 0.07
    sat = _satellite(adcs_api, _wheel(adcs_api, sensor))
    block = satellite_codec.encode_satellite(sat)
    row = SatelliteResult(np.zeros(1), {}, block)
    result = SimulationResult(2460000.5, 1, "Python", {"sat_000": row})
    loaded = SimulationResult.load(result.save(tmp_path / "wheel.h5"))
    original = loaded.satellites["sat_000"].to_satellite()
    np.testing.assert_array_equal(
        speed_config(original.adcs.reaction_wheels), speed_config(sat.adcs.reaction_wheels)
    )
    for target in ("Python", "C", "Rust"):
        restored = satellite_codec.decode_satellite(block, target).adcs.reaction_wheels
        np.testing.assert_array_equal(
            speed_config(restored), [[0.125, 1, 0.07, 0.03, 0.25, 0.25, 0.125, -0.01, -1.0, 0.8]]
        )
        assert restored[0].speed_sensor.bias_model.bias[0] == 0.05


def test_monte_carlo_draw_does_not_edit_design_encoder(adcs_api: ModuleType) -> None:
    walk = RandomWalkBias(0.2, 0.1)
    sensor = WheelSpeedSensor(bias=walk)
    sat = _satellite(adcs_api, _wheel(adcs_api, sensor))
    walk.bias[0] = 5.0
    first, _, _ = custom_inputs(sat, DynamicsConfig(), None)
    first.adcs.reaction_wheels[0].speed_sensor.bias = 2.0
    first.adcs.reaction_wheels[0].speed_sensor.bias_model.std_bias[0] = 1.0
    second, _, _ = custom_inputs(sat, DynamicsConfig(), None)
    for original in (sat, second):
        assert speed_config(original.adcs.reaction_wheels)[0, 2] == 0.1
        assert speed_config(original.adcs.reaction_wheels)[0, 4] == 0.2


def test_old_wheels_have_no_implicit_sensor(adcs_api: ModuleType) -> None:
    block = satellite_codec.encode_satellite(_satellite(adcs_api, _wheel(adcs_api)))
    assert "speed_sensor" not in block["reaction_wheels"][0]["config"]
    wheels = satellite_codec.decode_satellite(block).adcs.reaction_wheels
    assert wheels[0].speed_sensor is None
    with pytest.raises(ValueError, match=r"ReactionWheel\[0\].*WheelSpeedSensor"):
        speed_config(wheels)
    with pytest.raises(TypeError, match="speed_sensor"):
        _wheel(adcs_api, "ideal")


@pytest.mark.parametrize(
    "kwargs",
    [
        {"bias": Bias([0.0, 0.0, 0.0])},
        {"bias": Bias(0.0, -0.1)},
        {"bias": np.nan},
        {"bias": Bias(0.0, 0.1, (0.1, 0.2))},
        {"noise": -0.1},
        {"noise": np.inf},
        {"resolution": -0.1},
        {"resolution": np.nan},
    ],
)
def test_invalid_encoder_settings(kwargs: dict[str, Any]) -> None:
    with pytest.raises(ValueError, match="WheelSpeedSensor"):
        WheelSpeedSensor(**kwargs)
