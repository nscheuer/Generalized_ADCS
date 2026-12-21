"""``Solver.dynamics`` that differs from the dynamics given to ``simulate()`` is rejected.

``simulate()`` takes its force and torque models from its own ``dynamics``
argument. A model given only to the ``Solver`` used to be dropped without a
message. Passing the same configuration to both, as the repository's own tests
do, stays valid, and so do ``None`` and an empty configuration. A different
configuration raises ``ValueError`` before any integration, on every backend.
The check is the shared validation that every ``simulate()`` runs first, so
``simulate()`` is called here with stand-ins that could not run.
"""

from types import SimpleNamespace

import pytest

from GenADCS.backends.python import simulate
from GenADCS.backends.shared.validation import validate_simulation_config

BACKENDS = ("Python", "C", "Rust")
MODEL_A = object()
MODEL_B = object()


def _config(forces=(), torques=()):
    return SimpleNamespace(forces=list(forces), torques=list(torques))


def _satellite():
    return SimpleNamespace(adcs=None, obc=None)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize(
    "solver_dynamics",
    [None, _config(), "same", "equal"],
)
def test_none_empty_same_or_equal_dynamics_is_accepted(backend, solver_dynamics):
    dynamics = _config(torques=[MODEL_A])
    if solver_dynamics == "same":
        solver_dynamics = dynamics
    elif solver_dynamics == "equal":
        solver_dynamics = _config(torques=[MODEL_A])
    solver = SimpleNamespace(dynamics=solver_dynamics)
    validate_simulation_config(_satellite(), backend, solver, dynamics)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize(
    ("solver_dynamics", "dynamics"),
    [
        (_config(torques=[MODEL_A]), _config()),
        (_config(torques=[MODEL_A]), _config(torques=[MODEL_B])),
        (_config(forces=[MODEL_A]), _config(torques=[MODEL_A])),
    ],
)
def test_different_dynamics_is_rejected(backend, solver_dynamics, dynamics):
    solver = SimpleNamespace(dynamics=solver_dynamics)
    with pytest.raises(ValueError, match="differ from the dynamics passed to simulate"):
        validate_simulation_config(_satellite(), backend, solver, dynamics)


def test_python_simulate_raises_before_integrating():
    solver = SimpleNamespace(dynamics=_config(torques=[MODEL_A]))
    with pytest.raises(ValueError, match="Solver.dynamics"):
        simulate(_satellite(), None, _config(), None, solver, backend="Python")


@pytest.mark.parametrize("backend", BACKENDS)
def test_separately_constructed_array_models(backend):
    from GenADCS.backends.python.dynamics import (
        BodyFixedForceModel,
        ConstantTorqueModel,
    )

    def models():
        return _config(
            forces=[BodyFixedForceModel([0, 1, 0], point_b=[1, 0, 0])],
            torques=[ConstantTorqueModel([0, 0, 1])],
        )

    solver = SimpleNamespace(dynamics=models())
    dynamics = models()
    validate_simulation_config(_satellite(), backend, solver, dynamics)
    dynamics.torques[0].torque_b[0] = 1e-15
    with pytest.raises(ValueError, match="Solver.dynamics"):
        validate_simulation_config(_satellite(), backend, solver, dynamics)
    dynamics = models()
    dynamics.forces[0].point_b[0] = 2.0
    with pytest.raises(ValueError, match="Solver.dynamics"):
        validate_simulation_config(_satellite(), backend, solver, dynamics)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("settings", ({"mean": 1e-6}, {"bounds": (0.0, 0.0)}))
def test_disturbance_noise_settings_must_match(backend, settings):
    import numpy as np

    from GenADCS.backends.python.dynamics import ConstantTorqueModel
    from GenADCS.backends.python.noise import Noise

    def models(**kwargs):
        noise = Noise(1e-12 * np.eye(3), **kwargs)
        return _config(torques=[ConstantTorqueModel(np.zeros(3), noise)])

    solver = SimpleNamespace(dynamics=models(**settings))
    validate_simulation_config(_satellite(), backend, solver, models(**settings))
    with pytest.raises(ValueError, match="Solver.dynamics"):
        validate_simulation_config(_satellite(), backend, solver, models())


@pytest.mark.parametrize("backend", BACKENDS)
def test_solver_compares_current_disturbance_amplitude(backend: str) -> None:
    from GenADCS.backends.python.dynamics import ConstantTorqueModel
    from GenADCS.backends.python.noise import GaussianWhiteNoise

    noise = GaussianWhiteNoise(1e-5)
    a = ConstantTorqueModel([0.0, 0.0, 0.0], noise)
    b = ConstantTorqueModel([0.0, 0.0, 0.0], GaussianWhiteNoise(1e-5))
    solver = SimpleNamespace(dynamics=_config(torques=[a]))
    dynamics = _config(torques=[b])
    b.noise = GaussianWhiteNoise(4e-5)
    with pytest.raises(ValueError, match="Solver.dynamics"):
        validate_simulation_config(_satellite(), backend, solver, dynamics)
    noise.standard_deviation = 4e-5
    validate_simulation_config(_satellite(), backend, solver, dynamics)
