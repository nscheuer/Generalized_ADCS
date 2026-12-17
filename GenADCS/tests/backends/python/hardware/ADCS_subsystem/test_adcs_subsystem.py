"""Tests for the Python ADCSSubsystem data container."""

import pytest

from GenADCS.backends.python.hardware.ADCS_subsystem import (
    ADCSSubsystem,
    Magnetorquer,
    ReactionWheel,
)


def test_default_actuator_collections_are_empty_and_independent() -> None:
    first, second = ADCSSubsystem(), ADCSSubsystem()
    assert first.reaction_wheels == ()
    assert first.magnetorquers == ()
    first.reaction_wheels = [ReactionWheel((0, 0, 0), (1, 0, 0), 0.04, 0.2, 5.0)]
    first.magnetorquers = [Magnetorquer((0, 1, 0), (0, 0, 1), 0.3)]
    assert len(first.reaction_wheels) == len(first.magnetorquers) == 1
    assert second.reaction_wheels == second.magnetorquers == ()


def test_positional_and_keyword_construction_preserve_actuator_references() -> None:
    wheel = ReactionWheel((1, 2, 3), (0, 0, 1), 0.05, 0.15, 3.0)
    mtq = Magnetorquer((0, 1, 0), (1, 0, 0), 0.25)
    wheels, magnetorquers = [wheel], [mtq]
    positional = ADCSSubsystem(wheels, magnetorquers)
    keyword = ADCSSubsystem(reaction_wheels=wheels, magnetorquers=magnetorquers)
    assert positional.reaction_wheels[0] is wheel
    assert positional.magnetorquers[0] is mtq
    assert keyword.reaction_wheels[0] is wheel
    assert keyword.magnetorquers[0] is mtq


def test_replacement_keeps_the_devices_mutable() -> None:
    subsystem = ADCSSubsystem()
    wheel = ReactionWheel((0, 0, 0), (0, 1, 0), 0.03, 0.1, 2.0)
    mtq = Magnetorquer((0, 0, 1), (1, 0, 0), 0.2)
    subsystem.reaction_wheels = [wheel]
    subsystem.magnetorquers = [mtq]
    subsystem.reaction_wheels[0].max_torque = 0.12
    assert subsystem.reaction_wheels[0] is wheel
    assert wheel.max_torque == 0.12
    assert subsystem.magnetorquers[0] is mtq


def test_value_equality_repr_and_slotted_instance_contract() -> None:
    wheel_a = ReactionWheel((0, 0, 0), (0, 0, 1), 0.04, 0.2, 5.0)
    wheel_b = ReactionWheel((0, 0, 0), (0, 0, 1), 0.04, 0.2, 5.0)
    first = ADCSSubsystem([wheel_a], [])
    equivalent = ADCSSubsystem([wheel_b], [])
    assert first == equivalent
    assert "ADCSSubsystem" in repr(first)
    with pytest.raises(AttributeError):
        first.description = "extra field"


def test_replacing_an_actuator_sequence_does_not_change_other_subsystems() -> None:
    wheels = [ReactionWheel((0, 0, 0), (0, 0, 1), 0.04, 0.2, 5.0)]
    first, second = ADCSSubsystem(wheels), ADCSSubsystem(wheels)
    first.reaction_wheels = ()
    assert first.reaction_wheels == ()
    assert second.reaction_wheels == (wheels[0],)
