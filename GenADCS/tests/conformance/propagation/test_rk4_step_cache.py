"""An RK4 step must use the input objects supplied on this call."""

from importlib import import_module
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest


def _inputs(api: SimpleNamespace):
    state = api.state.State(
        api.state.AttitudeState([1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0]),
        api.state.OrbitalState.from_cartesian([7e6, 0.0, 0.0], [0.0, 7500.0, 0.0], 2461000.5),
    )
    satellite = api.hardware.Satellite(api.hardware.SatelliteGeometry(10.0, 0.1 * np.eye(3)))
    return state, satellite, api.environment.Environment()


@pytest.mark.parametrize("first, second", [(1e-3, -1e-3), (1e-3, 0.0), (0.0, 1e-3)])
def test_new_dynamics_does_not_inherit_old_torque(
    propagation_backend: SimpleNamespace,
    monkeypatch: pytest.MonkeyPatch,
    first: float,
    second: float,
) -> None:
    api = propagation_backend
    module = import_module(api.propagation.CoupledRK4Propagator.__module__)

    def recycled_id(_: object) -> int:
        return 42

    # Simulate address reuse deterministically, only in this wrapper.
    monkeypatch.setattr(module, "id", recycled_id, raising=False)
    torque = import_module(f"GenADCS.backends.{api.name}.dynamics").ConstantTorqueModel
    state, satellite, environment = _inputs(api)
    dt = 0.5
    prop = api.propagation.CoupledRK4Propagator(dt)
    for command, expected in [(first, first), (second, first + second)]:
        state = prop.step(
            state,
            satellite,
            environment,
            api.config.DynamicsConfig(torques=[torque([0.0, 0.0, command])]),
        )
        # Constant torque on a spherical bus gives delta omega = tau * dt / J.
        np.testing.assert_allclose(
            state.attitude.rates, [0.0, 0.0, expected * dt / 0.1], rtol=0.0, atol=1e-13
        )


def test_only_identical_inputs_reuse_runtime(propagation_backend: SimpleNamespace) -> None:
    api = propagation_backend
    module = import_module(api.propagation.CoupledRK4Propagator.__module__)
    state, satellite, environment = _inputs(api)
    _, new_satellite, new_environment = _inputs(api)
    dynamics = api.config.DynamicsConfig()
    prop = api.propagation.CoupledRK4Propagator(0.5)
    with patch.object(module, "_prepare", wraps=module._prepare) as prepare:
        state = prop.step(state, satellite, environment, dynamics)
        state = prop.step(state, satellite, environment, dynamics)
        assert prepare.call_count == 1
        state = prop.step(state, new_satellite, environment, dynamics)
        assert prepare.call_count == 2
        state = prop.step(state, new_satellite, new_environment, dynamics)
        assert prepare.call_count == 3
        prop.reset_runtime()
        prop.step(state, new_satellite, new_environment, dynamics)
        assert prepare.call_count == 4
