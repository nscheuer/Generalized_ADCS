"""``Solver.dynamics`` holds no force or torque model on every backend.

``simulate()`` takes its force and torque models from its own ``dynamics``
argument. A model given only to the ``Solver`` used to be dropped without a
message, and the run came out as if no disturbance had been configured. The
field stays for compatibility, so an empty ``DynamicsConfig`` or ``None`` is
accepted and a configuration with a model raises ``ValueError``, when the
solver is built and when the field is assigned. Expected values: a model in
either list is rejected, an empty configuration never is.
"""

from importlib import import_module
from types import SimpleNamespace

import pytest


@pytest.fixture(params=("python", "cpp", "rust"))
def backend(request: pytest.FixtureRequest) -> SimpleNamespace:
    name = request.param
    return SimpleNamespace(
        name=name,
        config=import_module(f"GenADCS.backends.{name}.config"),
        dynamics=import_module(f"GenADCS.backends.{name}.dynamics"),
        propagation=import_module(f"GenADCS.backends.{name}.propagation"),
        solver=import_module(f"GenADCS.backends.{name}.solver"),
    )


def _coupled(backend: SimpleNamespace):
    return backend.solver.CoupledSolver(
        backend.propagation.CoupledRK4Propagator(0.25), tf=1.0, progress=False
    )


def _torque_model(backend: SimpleNamespace):
    return backend.dynamics.ConstantTorqueModel((1e-6, 0.0, 0.0))


def test_empty_or_missing_dynamics_is_accepted(backend: SimpleNamespace) -> None:
    for dynamics in (None, backend.config.DynamicsConfig()):
        solver = backend.solver.Solver(dynamics=dynamics, coupled=_coupled(backend))
        assert len(solver.dynamics.forces) == 0
        assert len(solver.dynamics.torques) == 0
    assert len(backend.solver.Solver(coupled=_coupled(backend)).dynamics.torques) == 0


def test_dynamics_with_a_model_is_rejected_on_construction(
    backend: SimpleNamespace,
) -> None:
    configured = backend.config.DynamicsConfig(torques=[_torque_model(backend)])
    with pytest.raises(ValueError, match="not used by simulate"):
        backend.solver.Solver(dynamics=configured, coupled=_coupled(backend))


def test_dynamics_with_a_model_is_rejected_on_assignment(
    backend: SimpleNamespace,
) -> None:
    solver = backend.solver.Solver(coupled=_coupled(backend))
    configured = backend.config.DynamicsConfig(torques=[_torque_model(backend)])
    with pytest.raises(ValueError, match="not used by simulate"):
        solver.dynamics = configured
    assert len(solver.dynamics.torques) == 0
    solver.dynamics = backend.config.DynamicsConfig()
    solver.dynamics = None
    assert len(solver.dynamics.torques) == 0


def test_dynamics_that_is_not_a_configuration_is_rejected(
    backend: SimpleNamespace,
) -> None:
    with pytest.raises(TypeError, match="DynamicsConfig"):
        backend.solver.Solver(dynamics=object(), coupled=_coupled(backend))
