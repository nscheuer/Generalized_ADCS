"""``DynamicsConfig.forces`` and ``.torques`` are read-only tuples on every backend.

C++ and Rust used to return a fresh list from each getter, so
``config.torques.append(model)`` changed a copy and the model never entered
the run, while Python appended to its stored list (issue #1068). Every backend
now returns a tuple, so the append raises ``AttributeError``, and assigning a
new sequence is the one way to change the models.
"""

from importlib import import_module
from types import SimpleNamespace

import numpy as np
import pytest

DT = 0.5
INERTIA = 0.1


def _torque_model(api: SimpleNamespace, z: float) -> object:
    return import_module(f"GenADCS.backends.{api.name}.dynamics").ConstantTorqueModel([0.0, 0.0, z])


def _step(api: SimpleNamespace, dynamics: object) -> np.ndarray:
    state = api.state.State(
        api.state.AttitudeState([1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0]),
        api.state.OrbitalState.from_cartesian([7e6, 0.0, 0.0], [0.0, 7500.0, 0.0], 2461000.5),
    )
    satellite = api.hardware.Satellite(api.hardware.SatelliteGeometry(10.0, INERTIA * np.eye(3)))
    propagator = api.propagation.CoupledRK4Propagator(DT)
    after = propagator.step(state, satellite, api.environment.Environment(), dynamics)
    return np.asarray(after.attitude.rates, dtype=float)


def test_getters_return_tuples_and_append_raises(propagation_backend: SimpleNamespace) -> None:
    api = propagation_backend
    model = _torque_model(api, 1e-3)
    config = api.config.DynamicsConfig(forces=[], torques=[model])

    forces: tuple[object, ...] = config.forces
    torques: tuple[object, ...] = config.torques
    assert type(forces) is tuple and forces == ()
    assert type(torques) is tuple and torques[0] is model
    with pytest.raises(AttributeError):
        config.torques.append(model)
    with pytest.raises(AttributeError):
        config.forces.append(model)
    assert config.torques == (model,)

    config.torques = [model, model]
    assert config.torques == (model, model)


def test_reassigned_torques_take_effect_in_a_run(propagation_backend: SimpleNamespace) -> None:
    api = propagation_backend
    config = api.config.DynamicsConfig()
    np.testing.assert_array_equal(_step(api, config), np.zeros(3))

    # Constant torques are summed; on a spherical bus delta omega = tau * dt / J.
    config.torques = [*config.torques, _torque_model(api, 1e-3)]
    config.torques = [*config.torques, _torque_model(api, 2e-3)]
    np.testing.assert_allclose(
        _step(api, config), [0.0, 0.0, 3e-3 * DT / INERTIA], rtol=0.0, atol=1e-13
    )
