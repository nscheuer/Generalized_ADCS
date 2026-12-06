"""Recorded rows map to sensor ticks by their whole step count.

The expected ticks are integer arithmetic: a row at whole step ``k`` holds
sensor tick ``k // N`` when ``k % N == 0``, and no tick otherwise.
"""

import numpy as np

from GenADCS.backends.python.hardware.ADCS_subsystem.sensors.sensor_sampling import (
    sensor_ticks,
)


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
