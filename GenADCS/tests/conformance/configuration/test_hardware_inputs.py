"""Common input rules for hardware configuration across the three backends."""

import numpy as np
import pytest

from .conftest import IDENTITY, ZERO, module_of


@pytest.mark.parametrize("modes", ["SCIENCE", b"SCIENCE", ("SCIENCE", 1)])
def test_ace_monitor_rejects_invalid_mode_sequences(api, modes) -> None:
    with pytest.raises(TypeError):
        api.hardware.ACEMonitor(0.1, modes=modes)


def test_ace_monitor_preserves_a_single_mode_name(api) -> None:
    monitor = api.hardware.ACEMonitor(0.1, modes=("SCIENCE",))
    assert tuple(monitor.modes) == ("SCIENCE",)


def test_star_tracker_accepts_unlimited_saturation(api) -> None:
    tracker = api.sensors.AutonomousStarTracker(
        ZERO, IDENTITY, IDENTITY, np.inf, 1e-10 * np.eye(3), ZERO
    )
    assert tracker.saturation_value == np.inf


@pytest.mark.parametrize("limit", [0.0, -1.0, -np.inf, np.nan])
def test_star_tracker_rejects_invalid_saturation(api, limit: float) -> None:
    with pytest.raises(ValueError, match="saturation_value"):
        api.sensors.AutonomousStarTracker(
            ZERO, IDENTITY, IDENTITY, limit, 1e-10 * np.eye(3), ZERO
        )


@pytest.mark.parametrize("reverse", [False, True])
def test_goal_directions_accept_strided_columns(api, reverse: bool) -> None:
    goals = module_of(api, "hardware.ADCS_subsystem.goals")
    direction = np.eye(3)[:, 2]
    if reverse:
        direction = direction[::-1]
    assert not direction.flags.c_contiguous
    nadir = goals.NadirGoal(boresight=direction)
    target = goals.CoordinateGoal(0.0, 0.0, boresight=direction)
    vector = goals.VectorGoal(direction, body_axis=direction)
    expected = [1.0, 0.0, 0.0] if reverse else [0.0, 0.0, 1.0]
    for value in (nadir._boresight, target._boresight, vector.inertial_vector, vector.body_axis):
        np.testing.assert_array_equal(value, expected)


@pytest.mark.parametrize("length", [2, 4])
def test_goal_rejects_strided_directions_of_wrong_length(api, length: int) -> None:
    goals = module_of(api, "hardware.ADCS_subsystem.goals")
    with pytest.raises(ValueError, match="inertial_vector"):
        goals.VectorGoal(np.ones((length, 2))[:, 0])


@pytest.mark.parametrize("op", ["And", "Or"])
def test_boolean_trigger_constructor(api, op: str) -> None:
    combine = getattr(api.hardware, op)
    a = api.hardware.InEclipse()
    b = api.hardware.MissionTimeAfter(1.0)
    assert tuple(combine(triggers=(a, b)).triggers) == (a, b)
    assert tuple(combine((a, b)).triggers) == (a, b)
    with pytest.raises(TypeError):
        combine(a, triggers=(a, b))
    if api.name == "rust":
        # Preserve the pre-existing variadic Rust call and nested flattening.
        c = api.hardware.MissionTimeAfter(2.0)
        assert tuple(combine(combine(a, b), c).triggers) == (a, b, c)
