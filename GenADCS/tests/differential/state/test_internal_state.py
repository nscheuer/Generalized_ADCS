from importlib import import_module
from typing import Any

import numpy as np
import pytest


@pytest.mark.parametrize("momentum", [[], [0], [1.25, -2.5, 0.125]])
def test_momentum_values_agree(state_backends: Any, momentum: Any) -> None:
    results = [module.InternalState(momentum) for module in state_backends.values()]
    for result in results[1:]:
        np.testing.assert_array_equal(result.wheel_momentum, results[0].wheel_momentum)


def test_wheel_source_values_agree(state_backends: Any) -> None:
    results = []
    for name, module in state_backends.items():
        adcs = import_module(f"GenADCS.backends.{name}.hardware.ADCS_subsystem")
        limits = {"max_torque": 1e-3, "max_momentum": 0.1}
        source = adcs.ADCSSubsystem(
            reaction_wheels=[
                adcs.ReactionWheel((0, 0, 0), (1, 0, 0), rotational_inertia=2e-4, **limits),
                adcs.ReactionWheel((0, 0, 0), (0, 1, 0), rotational_inertia=5e-4, **limits),
            ]
        )
        at_rest = module.WheelMomentumState(source)
        np.testing.assert_array_equal(at_rest.wheel_momentum, [0.0, 0.0])
        results.append(module.WheelMomentumState(source, wheel_speed=[312.5, -77.0]))
    for result in results[1:]:
        np.testing.assert_array_equal(result.wheel_momentum, results[0].wheel_momentum)


def test_nonfinite_momentum_rejected_everywhere(state_backends: Any) -> None:
    for module in state_backends.values():
        with pytest.raises(ValueError):
            module.InternalState([np.inf])
