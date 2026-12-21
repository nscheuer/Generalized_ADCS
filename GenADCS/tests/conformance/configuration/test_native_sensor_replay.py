"""Native C++ sensor records must also rebuild on Python and Rust."""

from pathlib import Path
from typing import Any, cast

import numpy as np
import pytest

import GenADCS as g
from GenADCS.backends.shared.simulationresult.configuration import CodecError

IDENTITY = np.array([1.0, 0.0, 0.0, 0.0])


def _satellite(bias: float, *, model: bool = False) -> g.Satellite:
    # The estimator's assumptions must survive independently of the plant.
    scale = 1.4 if model else 1.0
    navigation = np.diag([1.0, 2.0, 3.0, 0.004, 0.005, 0.006]) * scale
    offset = bias * np.array([1.0, -2.0, 3.0, 0.01, -0.02, 0.03])
    covariance = scale * 1e-8 * np.array([[1.0, 0.2], [0.2, 2.0]])
    angles = np.array([1.35, 1.3]) if model else np.array([1.45, 1.38])
    angular_bias = bias * np.array([0.001, -0.002])
    sun = np.array([0.0, 1.0, 0.0, 0.0])
    earth = np.array([1.0, 0.0, -1.0, 0.0]) / np.sqrt(2.0)
    sensors = [
        g.GNSS(navigation, offset),
        g.FineSunSensor(np.zeros(3), sun, IDENTITY, covariance, angular_bias, angles),
        g.FineEarthSensor(np.zeros(3), earth, IDENTITY, 2 * covariance, -angular_bias, angles),
    ]
    return g.Satellite(
        g.SatelliteGeometry(5.0, 0.1 * np.eye(3)),
        g.ADCSSubsystem(
            sensors=sensors,
            estimator=None
            if model
            else g.AttitudeMEKF(IDENTITY, np.zeros(3), 1e-5 * np.eye(6), 1e-7),
            orbit_estimator=None if model else g.OrbitGNSS(),
            N=1,
        ),
    )


def _native_run(plant: g.Satellite, model: g.Satellite) -> g.SimulationResult:
    # This epoch and the sensor orientations put both targets inside the fields of view.
    state = g.State(
        g.AttitudeState(IDENTITY, np.zeros(3)),
        g.OrbitalState.from_cartesian([-7e6, 0, 0], [0, -7500, 0], 2461000.5),
    )
    run = g.simulate(
        plant,
        g.Environment(ephemeris=g.DE421()),
        g.DynamicsConfig(),
        state,
        g.CoupledSolver(g.CoupledRK4Propagator(1.0), tf=2.0, progress=False),
        resultsformat=g.ResultsFormat(
            gnss_reading=True,
            fine_sun_sensor_reading=True,
            fine_earth_sensor_reading=True,
            estimated_attitude=True,
            estimated_position=True,
        ),
        backend="C",
        model_satellite=model,
        seed=44,
    )
    # A C++ solver alone would still save Python hardware.
    return run.rerun(backend="C")


@pytest.mark.parametrize("target", ["Python", "Rust"])
@pytest.mark.parametrize("bias", [0.0, 1.0])
def test_replay_cpp_sensor_arrays(target: str, bias: float, tmp_path: Path) -> None:
    plant = _satellite(bias)
    model = _satellite(1.0 - bias, model=True)
    native = _native_run(plant, model)
    saved = g.SimulationResult.load(native.save(tmp_path / "native.h5"))
    assert saved.configuration is not None and saved.configuration["object_backend"] == "C"
    inputs = saved.to_inputs(backend=target)
    for key, expected in (("satellite", plant), ("model_satellite", model)):
        sensors = inputs[key].adcs.sensors
        for a, b in zip(sensors, expected.adcs.sensors, strict=True):
            assert isinstance(b, (g.GNSS, g.FineSunSensor, g.FineEarthSensor))
            np.testing.assert_array_equal(a.noise, b.noise)
            np.testing.assert_array_equal(a.bias, b.bias)
            if isinstance(b, (g.FineSunSensor, g.FineEarthSensor)):
                np.testing.assert_array_equal(a.fov_half_angles, b.fov_half_angles)

    replay = saved.rerun(backend=target)
    back = g.SimulationResult.load(replay.save(tmp_path / "replayed.h5")).rerun(backend="C")
    for key in (
        "gnss_reading",
        "fine_earth_sensor_reading",
        "fine_sun_sensor_reading",
        "estimated_attitude",
        "estimated_position",
    ):
        values = native.satellites["sat_000"].fields[key]
        assert values.size and np.isfinite(values).all()
        for result in (replay, back):
            np.testing.assert_allclose(
                result.satellites["sat_000"].fields[key], values, rtol=0, atol=1e-8
            )


def test_rust_rejects_changed_cpp_bias() -> None:
    native = _native_run(_satellite(0.0), _satellite(1.0, model=True))
    block = cast(dict[str, Any], native.satellites["sat_000"].satellite_config)  # pyright: ignore[reportUnknownMemberType]
    config = block["sensors"][0]["config"]
    bias = np.asarray(config["current_bias"])
    for bad in (
        np.abs(bias).tolist(),
        np.nextafter(bias, 1.0).tolist(),
        bias.reshape(2, 3).tolist(),
        bias.astype(np.float32),
        [1.0] * 6,
    ):
        config["current_bias"] = bad
        with pytest.raises(CodecError, match=r"cannot restore GNSS\.bias"):
            native.to_inputs(backend="Rust")
