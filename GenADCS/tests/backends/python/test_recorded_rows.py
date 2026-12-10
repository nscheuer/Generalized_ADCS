"""Row selection of ``simulate`` against integer arithmetic on the step index.

A run of ``steps`` steps recorded every ``every`` steps has rows at steps
0, every, 2 * every, ... and so ``steps // every + 1`` of them.
"""

import numpy as np
import pytest

from GenADCS.backends.python.simulate import recorded_rows


def test_keeps_every_row_of_a_twelve_day_run() -> None:
    # 1,060,000 s at dt = 0.1 s. RK4 rows end at step * dt.
    dt, steps = 0.1, 10_600_000
    times = np.arange(steps + 1) * dt

    np.testing.assert_array_equal(recorded_rows(times, dt, 1), np.arange(steps + 1))
    rows = recorded_rows(times, dt, 4)
    assert rows.size == steps // 4 + 1
    np.testing.assert_array_equal(rows, 4 * np.arange(steps // 4 + 1))


def test_keeps_adaptive_stops_that_are_an_ulp_off_the_step_time() -> None:
    # DOP853 stops every 3 steps at stop * (3 * dt), not (3 * stop) * dt.
    dt, stops = 0.1, 3_540_000
    times = np.arange(stops + 1) * (3 * dt)
    assert np.any(times != (3 * np.arange(stops + 1)) * dt)

    np.testing.assert_array_equal(recorded_rows(times, dt, 3), np.arange(stops + 1))
    np.testing.assert_array_equal(
        recorded_rows(times, dt, 6), 2 * np.arange(stops // 2 + 1)
    )


def test_drops_only_a_final_row_off_the_recording_grid() -> None:
    # tf = 1.1 s is not a whole step of dt = 0.25 s.
    times = np.array([0.0, 0.25, 0.5, 0.75, 1.0, 1.1])
    np.testing.assert_array_equal(recorded_rows(times, 0.25, 1), [0, 1, 2, 3, 4])
    np.testing.assert_array_equal(recorded_rows(times, 0.25, 2), [0, 2, 4])
    # tf = 1.0 s is step 10 of dt = 0.1 s, which is not a multiple of 3.
    np.testing.assert_array_equal(
        recorded_rows(np.array([0.0, 0.3, 0.6, 0.9, 1.0]), 0.1, 3), [0, 1, 2, 3]
    )
    # The final row holds tf itself: 0.3 is step 3 although 3 * 0.1 != 0.3.
    assert 3 * 0.1 != 0.3
    np.testing.assert_array_equal(
        recorded_rows(np.array([0.0, 0.1, 0.2, 0.3]), 0.1, 1), [0, 1, 2, 3]
    )
    assert recorded_rows(np.empty(0), 0.1, 1).size == 0


@pytest.mark.parametrize(("dt", "every"), [(0.0, 1), (np.nan, 1), (0.1, 0)])
def test_rejects_an_invalid_step_or_interval(dt: float, every: int) -> None:
    with pytest.raises(ValueError):
        recorded_rows(np.zeros(1), dt, every)
