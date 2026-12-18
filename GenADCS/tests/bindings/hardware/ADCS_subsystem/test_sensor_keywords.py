"""Keyword inputs match the Python sensor API on both native bindings."""

from collections.abc import Iterator
from importlib import import_module
from inspect import signature
from typing import Any

import numpy as np
import pytest

IDENTITY = np.array([1.0, 0.0, 0.0, 0.0])
DIRECTION = np.array([0.0, 0.0, 1.0])
VECTOR = np.array([0.1, 0.2, -0.3])


def _sensor(api: Any, name: str) -> Any:
    cls = getattr(api, name)
    if name == "GNSS":
        return cls(noise=1e-8 * np.eye(6), bias=np.zeros(6))
    mount = dict(position=np.zeros(3), orientation=IDENTITY, misalignment=IDENTITY)
    if name in ("FineSunSensor", "FineEarthSensor"):
        return cls(
            **mount, noise=1e-8 * np.eye(2), bias=np.zeros(2), fov_half_angles=np.ones(2)
        )
    if name == "CoarseSunSensor":
        return cls(
            **mount, normal=DIRECTION, sensitivity=1.0, saturation_value=10.0,
            noise_variance=1e-8, bias=0.0, fov_half_angle=1.0,
        )
    return cls(**mount, saturation_value=10.0, noise=1e-8 * np.eye(3), bias=np.zeros(3))


@pytest.mark.parametrize("backend", ["python", "cpp", "rust"])
@pytest.mark.parametrize(
    "name, inputs, expected",
    [
        ("Gyroscope", dict(angular_velocity_body=VECTOR), VECTOR),
        ("Magnetometer", dict(field_inertial=VECTOR, attitude=IDENTITY), VECTOR),
        (
            "Accelerometer",
            dict(acceleration_inertial=VECTOR, gravity_inertial=DIRECTION, attitude=IDENTITY),
            VECTOR - DIRECTION,
        ),
        (
            "GNSS",
            dict(position_inertial=VECTOR, velocity_inertial=DIRECTION),
            np.r_[VECTOR, DIRECTION],
        ),
        ("AutonomousStarTracker", dict(attitude=IDENTITY), IDENTITY),
        ("CoarseSunSensor", dict(sun_inertial=DIRECTION, attitude=IDENTITY), 1.0),
        ("FineSunSensor", dict(sun_inertial=DIRECTION, attitude=IDENTITY), np.zeros(2)),
        ("FineEarthSensor", dict(earth_inertial=DIRECTION, attitude=IDENTITY), np.zeros(2)),
    ],
)
def test_sensor_keywords(
    backend: str, name: str, inputs: dict[str, Any], expected: Any
) -> None:
    api = import_module(f"GenADCS.backends.{backend}.hardware.ADCS_subsystem.sensors")
    sensor = _sensor(api, name)
    # Reverse the order so the call depends on the names, including the Earth
    # direction on the C++ sensor that inherits from the Sun sensor.
    kwargs = dict(reversed(inputs.items()))
    for kind in (
        "noiseless_biasfree", "noiseless_biased", "noisy_biasfree", "noisy_biased"
    ):
        method = getattr(sensor, f"{kind}_measurement")
        reading = method(**kwargs)
        assert np.shape(reading) == np.shape(expected)
        if kind.startswith("noiseless"):
            np.testing.assert_allclose(reading, expected, atol=1e-14)

    if name in ("Gyroscope", "GNSS"):
        return
    if name == "AutonomousStarTracker":
        np.testing.assert_allclose(
            sensor.residual(estimated_attitude=IDENTITY, measured_attitude=IDENTITY),
            np.zeros(3),
        )
        kwargs = {}
    else:
        assert np.isfinite(
            sensor.jacobian_relative_quaternion(delta_quaternion=IDENTITY, **kwargs)
        ).all()
    assert np.isfinite(sensor.jacobian_relative_mrp(delta_mrp=VECTOR, **kwargs)).all()
    assert np.isfinite(
        sensor.jacobian_relative_angle_vector(delta_angle=VECTOR, **kwargs)
    ).all()
    if name == "Magnetometer":
        information = sensor.fisher_information_matrix(field_covariance=np.eye(3), **kwargs)
        assert information.shape == (3, 3)


# One entry per affected binding. Double-check the names against the reference
# at runtime, so a change in either signature breaks this contract.
def _rust_alias_cases() -> Iterator[tuple[str, str, tuple[str, ...]]]:
    for name, inputs in (
        ("Accelerometer", ("a", "g", "q")),
        ("FineEarthSensor", ("earth", "attitude")),
        ("FineSunSensor", ("sun", "attitude")),
        ("GNSS", ("position", "velocity")),
        ("Gyroscope", ("w",)),
        ("Magnetometer", ("field", "q")),
    ):
        for noise in ("noiseless", "noisy"):
            for bias in ("biasfree", "biased"):
                yield name, f"{noise}_{bias}_measurement", inputs
        if name in ("GNSS", "Gyroscope"):
            continue
        delta = "delta" if name.startswith("Fine") else "d"
        for kind in ("quaternion", "mrp", "angle_vector"):
            yield name, f"jacobian_relative_{kind}", (*inputs, delta)
    yield "Magnetometer", "fisher_information_matrix", ("field", "q", "cov")
    yield "AutonomousStarTracker", "residual", ("measured", "estimated")
    for kind in ("mrp", "angle_vector"):
        yield "AutonomousStarTracker", f"jacobian_relative_{kind}", ("d",)


@pytest.mark.parametrize("name, method, legacy", tuple(_rust_alias_cases()))
def test_rust_keyword_aliases(name: str, method: str, legacy: tuple[str, ...]) -> None:
    root = "GenADCS.backends.{}.hardware.ADCS_subsystem.sensors"
    reference = getattr(import_module(root.format("python")), name)
    sensor = _sensor(import_module(root.format("rust")), name)
    call = getattr(sensor, method)
    preferred = tuple(signature(getattr(reference, method)).parameters)[1:]
    assert tuple(signature(call).parameters) == preferred
    examples = {
        "attitude": IDENTITY,
        "gravity_inertial": DIRECTION,
        "earth_inertial": DIRECTION,
        "sun_inertial": DIRECTION,
        "velocity_inertial": DIRECTION,
        "field_covariance": np.eye(3),
        "measured_attitude": [0.8, 0.0, 0.6, 0.0],
        "estimated_attitude": IDENTITY,
        "delta_quaternion": [0.6, 0.8, 0.0, 0.0],
        "delta_angle": [0.01, 0.06, 0.13],
        "delta_mrp": [0.11, 0.15, 0.08],
    }
    values = tuple(examples.get(key, VECTOR) for key in preferred)
    sensor.reset_noise_seed(42)
    expected = call(*values)
    assert np.all(np.isfinite(expected))
    mixed = tuple(old if i % 2 else preferred[i] for i, old in enumerate(legacy))
    for names in (legacy, preferred, mixed):
        sensor.reset_noise_seed(42)
        kwargs = dict(reversed(list(zip(names, values, strict=True))))
        np.testing.assert_array_equal(call(**kwargs), expected)

    sensor.reset_noise_seed(42)
    np.testing.assert_array_equal(call(*values[:-1], **{legacy[-1]: values[-1]}), expected)

    # Reject duplicates before array conversion or a noise draw. Explicit
    # None counts as a supplied value, even for a legacy spelling.
    sensor.reset_noise_seed(42)
    for old, new in zip(legacy, preferred, strict=True):
        if old == new:
            continue
        assert f"`{old}`" in call.__doc__
        with pytest.raises(TypeError, match=new):
            call(*values, **{old: None})
        with pytest.raises(TypeError, match=new):
            call(*values, **{new: None})
        kwargs = dict(zip(preferred, values, strict=True))
        kwargs[old] = kwargs[new]
        with pytest.raises(TypeError, match=new):
            call(**kwargs)
    with pytest.raises(TypeError, match=preferred[-1]):
        call(*values[:-1])
    with pytest.raises(TypeError, match="unexpected"):
        call(*values, invalid=True)
    with pytest.raises(TypeError):
        call(*values, None)
    np.testing.assert_array_equal(call(*values), expected)
