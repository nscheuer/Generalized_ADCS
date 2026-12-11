"""Constructor, noise/bias, and field tests for ReactionWheel."""

import numpy as np
import pytest

from GenADCS.backends.python.hardware.ADCS_subsystem import ReactionWheel
from GenADCS.backends.python.hardware.ADCS_subsystem.actuators.reaction_wheel import (
    reaction_wheel_axis,
)


def test_required_fields_and_defaults() -> None:
    wheel = ReactionWheel((1.0, 2.0, 3.0), (0.0, 0.0, 1.0), 0.04, 0.2, 5.0)
    assert wheel.position == (1.0, 2.0, 3.0)
    assert wheel.orientation == (0.0, 0.0, 1.0)
    assert wheel.rotational_inertia == 0.04
    assert wheel.max_torque == 0.2
    assert wheel.max_momentum == 5.0
    assert wheel.misalignment == (0.0, 0.0, 0.0)
    assert wheel.noise == 0.0
    assert wheel.bias == 0.0


def test_noise_and_bias_validation() -> None:
    wheel = ReactionWheel((0, 0, 0), (0, 1, 0), 0.05, 0.15, 3.0, noise=0.01, bias=-0.02)
    assert wheel.noise == 0.01
    assert wheel.bias == -0.02
    with pytest.raises(ValueError):
        ReactionWheel((0, 0, 0), (0, 1, 0), 0.05, 0.15, 3.0, noise=-0.1)
    with pytest.raises(ValueError):
        ReactionWheel((0, 0, 0), (0, 1, 0), 0.05, 0.15, 3.0, bias=float("nan"))


def test_fields_are_mutable_instance_is_slotted_and_missing_arguments_fail() -> None:
    wheel = ReactionWheel((0, 0, 0), (1, 0, 0), 0.03, 0.1, 2.0)
    wheel.position = (1, 0, 0)
    wheel.rotational_inertia = 0.05
    wheel.max_torque = 0.12
    wheel.max_momentum = 2.5
    wheel.misalignment = (0.01, 0.0, -0.01)
    wheel.noise = 0.03
    wheel.bias = 0.04
    assert wheel.position == (1, 0, 0)
    assert (wheel.rotational_inertia, wheel.max_torque, wheel.max_momentum) == (
        0.05,
        0.12,
        2.5,
    )
    assert wheel.misalignment == (0.01, 0.0, -0.01)
    assert (wheel.noise, wheel.bias) == (0.03, 0.04)
    with pytest.raises(AttributeError):
        wheel.extra = True
    with pytest.raises(TypeError):
        ReactionWheel((0, 0, 0), (1, 0, 0), 0.04, 0.2)


def test_constructor_preserves_supplied_mutable_values_without_coercion() -> None:
    position = [1, 2, 3]
    wheel = ReactionWheel(position, [0, 0, 1], 0.04, 0.2, 5.0)
    assert wheel.position is position
    position[0] = 8
    assert wheel.position == [8, 2, 3]


def test_axis_is_the_unit_vector_and_zero_or_non_finite_is_rejected() -> None:
    # (3, 0, 4) has length 5; (0, 0, 2) and (0, -0.25, 0) lie on body axes.
    np.testing.assert_allclose(
        reaction_wheel_axis((3.0, 0.0, 4.0)), (0.6, 0.0, 0.8), rtol=0.0, atol=1e-16
    )
    np.testing.assert_array_equal(reaction_wheel_axis([0, 0, 2]), (0.0, 0.0, 1.0))
    np.testing.assert_array_equal(reaction_wheel_axis((0.0, -0.25, 0.0)), (0.0, -1.0, 0.0))
    for axis in ((0.0, 0.0, 0.0), (0.0, float("nan"), 1.0), (float("inf"), 0.0, 0.0)):
        with pytest.raises(
            ValueError, match="^reaction wheel orientation must be a nonzero finite vector$"
        ):
            reaction_wheel_axis(axis)
    # The stored orientation is the vector the caller gave.
    assert ReactionWheel((0, 0, 0), (0.0, 0.0, 2.0), 0.04, 0.2, 5.0).orientation == (0.0, 0.0, 2.0)


@pytest.mark.parametrize("bad", (0.0, -1.0, float("nan"), float("inf")))
def test_rotor_inertia_and_limits_must_be_finite_and_positive(bad: float) -> None:
    with pytest.raises(ValueError, match="^rotational_inertia must be finite and positive$"):
        ReactionWheel((0, 0, 0), (0, 0, 1), bad, 0.2, 5.0)
    with pytest.raises(ValueError, match="^max_torque must be finite and positive$"):
        ReactionWheel((0, 0, 0), (0, 0, 1), 0.04, bad, 5.0)
    with pytest.raises(ValueError, match="^max_momentum must be finite and positive$"):
        ReactionWheel((0, 0, 0), (0, 0, 1), 0.04, 0.2, bad)
