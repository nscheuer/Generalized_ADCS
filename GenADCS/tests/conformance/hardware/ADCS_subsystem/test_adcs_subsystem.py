from typing import Any

import numpy as np
import pytest


def test_default_device_tuples_are_independent(adcs_api: Any) -> None:
    first, second = adcs_api.ADCSSubsystem(), adcs_api.ADCSSubsystem()
    assert first.reaction_wheels == second.reaction_wheels == ()
    assert first.magnetorquers == second.magnetorquers == ()
    first.reaction_wheels = [object()]
    assert second.reaction_wheels == ()


def test_constructor_and_assignment_keep_device_items(adcs_api: Any) -> None:
    wheel = adcs_api.ReactionWheel((0, 0, 0), (0, 0, 1), 0.1, 0.2, 1.0)
    torquer = adcs_api.Magnetorquer((0, 0, 0), (0, 0, 1), 0.3)
    system = adcs_api.ADCSSubsystem([wheel], [torquer])
    assert system.reaction_wheels[0] is wheel
    assert system.magnetorquers[0] is torquer
    system.magnetorquers = [torquer]
    assert len(system.magnetorquers) == 1
    assert system.magnetorquers[0] is torquer


@pytest.mark.parametrize("field", ("sensors", "reaction_wheels", "magnetorquers", "thrusters"))
def test_device_membership_is_a_tuple_on_construction_and_replacement(
    adcs_api: Any, field: str
) -> None:
    origin, axis = (0.0, 0.0, 0.0), (1.0, 0.0, 0.0)
    q = np.array([1.0, 0.0, 0.0, 0.0])
    make_device = {
        "sensors": lambda: adcs_api.sensors.Gyroscope(
            np.zeros(3), q, q, 10.0, 1e-8 * np.eye(3), np.zeros(3)
        ),
        "reaction_wheels": lambda: adcs_api.ReactionWheel(origin, axis, 0.1, 0.2, 1.0),
        "magnetorquers": lambda: adcs_api.Magnetorquer(origin, axis, 0.25),
        "thrusters": lambda: adcs_api.Thruster(origin, axis, 0.01, 60.0),
    }[field]
    first, second = make_device(), make_device()
    devices = [first]
    system = adcs_api.ADCSSubsystem(**{field: devices})
    devices.append(second)
    original = getattr(system, field)
    assert isinstance(original, tuple) and len(original) == 1
    assert original[0] is first
    with pytest.raises(AttributeError):
        getattr(system, field).append(second)
    with pytest.raises(TypeError):
        getattr(system, field)[0] = second

    setattr(system, field, devices)
    devices.clear()
    installed = getattr(system, field)
    assert isinstance(installed, tuple) and len(installed) == 2
    assert installed[0] is first and installed[1] is second
    assert len(original) == 1
    setattr(system, field, ())
    assert getattr(system, field) == ()
