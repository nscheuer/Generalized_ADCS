"""Sensors with a bias model read ``(1 + f) h + b`` and advance ``b`` in closed form."""

import numpy as np
import pytest

from GenADCS.backends.python.bias import (
    Bias,
    FixedBias,
    LinearDrift,
    RandomWalkBias,
    ScaleFactorError,
)
from GenADCS.backends.python.hardware.ADCS_subsystem.sensors import (
    GNSS,
    Accelerometer,
    AutonomousStarTracker,
    CoarseSunSensor,
    FineEarthSensor,
    FineSunSensor,
    Gyroscope,
    Magnetometer,
)

IDENTITY = np.array([1.0, 0.0, 0.0, 0.0])
ZERO = np.zeros(3)
NOISE = np.eye(3) * 1e-8


def three_axis(cls: type, bias: object, limit: float = 100.0):
    return cls(ZERO, IDENTITY, IDENTITY, limit, NOISE, bias)


def coarse(bias: object, saturation: float = 10.0) -> CoarseSunSensor:
    return CoarseSunSensor(
        ZERO,
        IDENTITY,
        IDENTITY,
        np.array([0.0, 0.0, 1.0]),
        2.0,
        saturation,
        1e-8,
        bias,
        np.pi / 2,
    )


def test_gyroscope_reads_scaled_rate_plus_bias() -> None:
    rate = np.array([0.1, -0.2, 0.3])
    offset = np.array([0.01, -0.02, 0.03])
    gain = np.array([0.01, 0.0, -0.02])
    sensor = three_axis(Gyroscope, Bias(offset, scale_factor_error=gain))
    np.testing.assert_allclose(
        sensor.noiseless_biased_measurement(rate),
        (1.0 + gain) * rate + offset,
        rtol=1e-14,
    )
    np.testing.assert_array_equal(sensor.noiseless_biasfree_measurement(rate), rate)
    np.testing.assert_array_equal(sensor.bias, offset)


def test_saturation_applies_to_the_scaled_value() -> None:
    sensor = three_axis(Gyroscope, ScaleFactorError(0.1), limit=0.25)
    rate = np.array([0.24, -0.24, 0.1])
    # 1.1 * 0.24 = 0.264 exceeds the 0.25 limit although the ideal rate does not.
    np.testing.assert_allclose(
        sensor.noiseless_biased_measurement(rate), [0.25, -0.25, 0.11], rtol=1e-14
    )
    np.testing.assert_array_equal(sensor.noiseless_biasfree_measurement(rate), rate)


def test_advance_bias_moves_the_bias_by_drift_and_scaled_draw() -> None:
    model = Bias([1e-3, 2e-3, 3e-3], [1e-5, 2e-5, 0.0], drift_rate=[0.0, 1e-6, -2e-6])
    sensor = three_axis(Gyroscope, model)
    draw = np.array([0.5, -1.5, 3.0])
    sensor.advance_bias(4.0, draw)
    expected = (
        np.array([1e-3, 2e-3, 3e-3])
        + np.array([0.0, 1e-6, -2e-6]) * 4.0
        + np.array([1e-5, 2e-5, 0.0]) * 2.0 * draw
    )
    np.testing.assert_allclose(sensor.bias, expected, rtol=1e-14)
    np.testing.assert_allclose(
        sensor.noiseless_biased_measurement(ZERO), expected, rtol=1e-14
    )
    # The model handed to the constructor is not touched: the sensor owns a copy.
    np.testing.assert_array_equal(model.bias, [1e-3, 2e-3, 3e-3])


def test_linear_drift_on_a_sensor_is_initial_value_plus_rate_times_time() -> None:
    sensor = three_axis(Magnetometer, LinearDrift(2e-9, 1e-7))
    for _ in range(100):
        sensor.advance_bias(0.5)
    np.testing.assert_allclose(sensor.bias, np.full(3, 1e-7 + 2e-9 * 50.0), rtol=1e-12)


def test_random_walk_on_a_sensor_uses_the_given_draw() -> None:
    sensor = three_axis(Accelerometer, RandomWalkBias(1e-4, 5e-3))
    sensor.advance_bias(9.0, np.array([1.0, 0.0, -2.0]))
    np.testing.assert_allclose(
        sensor.bias, 5e-3 + 1e-4 * 3.0 * np.array([1.0, 0.0, -2.0]), rtol=1e-14
    )


def test_constant_vector_and_fixed_bias_give_identical_readings() -> None:
    rate = np.array([0.1, -0.2, 0.3])
    vector = three_axis(Gyroscope, np.full(3, 1e-3))
    fixed = three_axis(Gyroscope, FixedBias(1e-3))
    np.testing.assert_array_equal(
        vector.noiseless_biased_measurement(rate),
        fixed.noiseless_biased_measurement(rate),
    )
    np.testing.assert_array_equal(
        vector.noisy_biased_measurement(rate), fixed.noisy_biased_measurement(rate)
    )
    vector.advance_bias(10.0)
    np.testing.assert_array_equal(vector.bias, np.full(3, 1e-3))


def test_magnetometer_and_accelerometer_scale_the_sensor_frame_vector() -> None:
    field = np.array([2e-5, -1e-5, 3e-5])
    offset = np.array([1e-7, 2e-7, -3e-7])
    magnetometer = three_axis(Magnetometer, Bias(offset, scale_factor_error=0.02))
    np.testing.assert_allclose(
        magnetometer.noiseless_biased_measurement(field, IDENTITY),
        1.02 * field + offset,
        rtol=1e-14,
    )
    acceleration, gravity = np.array([0.1, 0.2, -9.0]), np.array([0.0, 0.0, -9.8])
    accelerometer = three_axis(Accelerometer, Bias(0.01, scale_factor_error=-0.05))
    np.testing.assert_allclose(
        accelerometer.noiseless_biased_measurement(acceleration, gravity, IDENTITY),
        0.95 * (acceleration - gravity) + 0.01,
        rtol=1e-14,
    )


def test_coarse_sun_sensor_scales_the_cosine_response() -> None:
    sun = np.array([0.5, 0.0, np.sqrt(3.0) / 2.0])  # 30 deg off the +Z normal
    ideal = 2.0 * np.sqrt(3.0) / 2.0
    sensor = coarse(Bias(0.05, scale_factor_error=0.1))
    assert isinstance(sensor.bias, float)
    assert sensor.noiseless_biasfree_measurement(sun, IDENTITY) == pytest.approx(
        ideal, rel=1e-14
    )
    assert sensor.noiseless_biased_measurement(sun, IDENTITY) == pytest.approx(
        1.1 * ideal + 0.05, rel=1e-14
    )
    assert coarse(ScaleFactorError(0.1), saturation=1.8).noiseless_biased_measurement(
        sun, IDENTITY
    ) == pytest.approx(1.8)
    sensor.advance_bias(4.0)
    assert sensor.bias == 0.05
    drifting = coarse(LinearDrift(0.01, 0.05))
    drifting.advance_bias(4.0)
    assert drifting.bias == pytest.approx(0.09, rel=1e-14)


@pytest.mark.parametrize("cls", [FineSunSensor, FineEarthSensor])
def test_fine_direction_sensors_scale_both_angles(cls: type) -> None:
    def make(bias: object):
        return cls(
            ZERO, IDENTITY, IDENTITY, np.eye(2) * 1e-10, bias, np.array([1.0, 1.0])
        )

    direction = np.array([0.1, -0.2, 1.0])
    ideal = make(np.zeros(2)).noiseless_biasfree_measurement(direction, IDENTITY)
    assert np.all(np.abs(ideal) > 0.05)
    offset = np.array([1e-3, -2e-3])
    sensor = make(Bias(offset, scale_factor_error=[0.01, -0.03]))
    np.testing.assert_allclose(
        sensor.noiseless_biased_measurement(direction, IDENTITY),
        np.array([1.01, 0.97]) * ideal + offset,
        rtol=1e-14,
    )
    sensor.advance_bias(2.0, np.zeros(2))
    np.testing.assert_array_equal(sensor.bias, offset)


def test_gnss_scales_position_and_velocity() -> None:
    position = np.array([7.0e6, -1.0e5, 2.0e5])
    velocity = np.array([10.0, 7.5e3, -20.0])
    offset = np.array([5.0, -5.0, 2.0, 0.01, 0.02, -0.03])
    sensor = GNSS(np.eye(6), Bias(offset, drift_rate=1e-3, scale_factor_error=1e-6))
    np.testing.assert_allclose(
        sensor.noiseless_biased_measurement(position, velocity),
        (1.0 + 1e-6) * np.concatenate((position, velocity)) + offset,
        rtol=1e-14,
    )
    sensor.advance_bias(100.0, np.zeros(6))
    np.testing.assert_allclose(sensor.bias, offset + 0.1, rtol=1e-14)


def test_models_are_sized_at_construction() -> None:
    assert three_axis(Gyroscope, LinearDrift(1e-6)).bias_model.drift_rate.shape == (3,)
    assert GNSS(np.eye(6), RandomWalkBias(1.0)).bias_model.std_bias.shape == (6,)
    with pytest.raises(
        ValueError, match="Gyroscope bias model has 2 entries for a 3-output sensor"
    ):
        three_axis(Gyroscope, Bias([1.0, 2.0]))
    with pytest.raises(ValueError, match="CoarseSunSensor bias model has 3 entries"):
        coarse(Bias([1.0, 2.0, 3.0]))


def test_star_tracker_rejects_a_bias_model_it_would_ignore() -> None:
    def make(bias: object) -> AutonomousStarTracker:
        return AutonomousStarTracker(ZERO, IDENTITY, IDENTITY, 1.0, NOISE, bias)

    for model in (FixedBias(1e-3), LinearDrift(1e-6), ScaleFactorError(0.01)):
        with pytest.raises(ValueError, match="applies no bias"):
            make(model)
    make(np.zeros(3))
    make(Bias())
