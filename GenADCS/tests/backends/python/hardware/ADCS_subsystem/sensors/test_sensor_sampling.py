"""Recorded rows map to sensor ticks by their whole step count.

The expected ticks are integer arithmetic: a row at whole step ``k`` holds
sensor tick ``k // N`` when ``k % N == 0``, and no tick otherwise.
"""

import numpy as np

from GenADCS import Environment, ResultsFormat
from GenADCS.backends.python.hardware.ADCS_subsystem.sensors import (
    Accelerometer,
    Gyroscope,
)
from GenADCS.backends.python.hardware.ADCS_subsystem.sensors.sensor_sampling import (
    prepare_sensors,
    sensor_ticks,
)
from GenADCS.backends.python.simulate import _record_sensors


def test_sensor_ticks_follow_the_step_count_past_2_23_seconds():
    # One year at dt = 6.6 s with a sensor every third step. Past 2**23 s
    # (97 days) float times are spaced more than 1e-9 s apart, so matching a
    # row to its tick time within 1e-9 s misses ticks.
    dt, every = 6.6, 3
    steps = np.arange(0, 4_848_485, dtype=np.int64)
    times = steps.astype(np.float64) * dt
    expected = np.where(steps % every == 0, steps // every, -1)
    np.testing.assert_array_equal(sensor_ticks(times, dt, every), expected)

    on_tick = expected >= 0
    seconds_off = np.abs(times[on_tick] - expected[on_tick] * dt * every)
    assert np.count_nonzero(seconds_off >= 1e-9) > 0


def test_sensor_ticks_skip_rows_off_the_step_grid():
    dt = 0.25
    # An adaptive stop an ulp past step 4 is still step 4; a tf of 1.1 s ends a
    # remainder step off the grid and holds no tick.
    times = np.array([0.0, 0.25, 0.5, np.nextafter(1.0, 2.0), 1.1])
    np.testing.assert_array_equal(sensor_ticks(times, dt, 2), [0, -1, 1, 2, -1])
    np.testing.assert_array_equal(sensor_ticks(times, dt, 0), [-1] * 5)


def test_record_sensors_only_gathers_requested_columns_on_valid_ticks():
    q = np.array([1.0, 0.0, 0.0, 0.0])
    args = (np.zeros(3), q, q, 10.0, np.eye(3), np.zeros(3))
    config = prepare_sensors([Gyroscope(*args), Accelerometer(*args)], Environment())
    # Packed columns are gyro then accelerometer. Leave a gap long enough
    # to exercise more than one gather block, including a short final block.
    ticks = np.full(50_001, -1, dtype=np.int64)
    ticks[[0, 1, -1]] = [0, 2, 1]
    clean = np.arange(12.0).reshape(2, 6)
    reading = clean + 100.0
    assert _record_sensors(ResultsFormat(), config, ticks, clean, reading) == {}
    fields = _record_sensors(
        ResultsFormat(gyroscope_clean=True, accelerometer_reading=True),
        config,
        ticks,
        clean,
        reading,
    )
    assert set(fields) == {"gyroscope_clean", "accelerometer_reading"}
    gyro = fields["gyroscope_clean"]
    accel = fields["accelerometer_reading"]
    np.testing.assert_array_equal(gyro[[0, -1]], [[0, 1, 2], [6, 7, 8]])
    np.testing.assert_array_equal(accel[[0, -1]], [[103, 104, 105], [109, 110, 111]])
    # Tick 2 is out of range. Tick -1 must never index the last sample.
    assert np.isnan(gyro[1:-1]).all()
    assert np.isnan(accel[1:-1]).all()
