"""Regression tests for centralized backend capability validation (Issue #15)."""

from types import SimpleNamespace

import pytest

from GenADCS.backends.python import simulate
from GenADCS.backends.python.hardware.ADCS_subsystem.actuators import Magnetorquer
from GenADCS.backends.python.hardware.ADCS_subsystem.controllers import (
    AttitudeController,
    LPAllocator,
    QPAllocator,
)
from GenADCS.backends.python.hardware.ADCS_subsystem.goals import (
    NadirGoal,
    TwoVectorGoal,
    VectorGoal,
)


def _dummy_args():
    return (
        SimpleNamespace(planetary_body=SimpleNamespace(gravitational_parameter=3.986e14), ephemeris=None),
        SimpleNamespace(),
        SimpleNamespace(),
        SimpleNamespace(),
    )


def _sat_with_adcs(**adcs_kwargs):
    defaults = dict(
        N=1,
        sensors=(),
        reaction_wheels=(),
        magnetorquers=(),
        thrusters=(),
        estimator=None,
        controller=None,
        state_machine=None,
    )
    defaults.update(adcs_kwargs)
    return SimpleNamespace(adcs=SimpleNamespace(**defaults), obc=None)


class _CustomController:
    pass


class _CustomFeedback:
    pass


class _CustomFeedforward:
    pass


class _CustomDesaturation:
    pass


class _CustomGoal:
    pass


@pytest.mark.parametrize("backend", ["C", "Rust"])
@pytest.mark.parametrize("alloc_cls", [LPAllocator, QPAllocator])
def test_unsupported_allocator_rejected_on_native_backends(backend, alloc_cls):
    ctrl = type("AttitudeController", (), dict(
        feedback=None,
        feedforward=None,
        allocator=alloc_cls(),
        desaturation=None,
    ))()
    sat = _sat_with_adcs(controller=ctrl)
    env, dyn, state, solver = _dummy_args()
    with pytest.raises(NotImplementedError, match="Allocator"):
        simulate(sat, env, dyn, state, solver, backend=backend)


@pytest.mark.parametrize("backend", ["C", "Rust"])
def test_custom_controller_rejected_on_native_backends(backend):
    sat = _sat_with_adcs(controller=_CustomController())
    env, dyn, state, solver = _dummy_args()
    with pytest.raises(NotImplementedError, match="Controller '_CustomController'"):
        simulate(sat, env, dyn, state, solver, backend=backend)


@pytest.mark.parametrize("backend", ["C", "Rust"])
def test_custom_controller_in_state_machine_rejected_on_native_backends(backend):
    sm = SimpleNamespace(
        modes=(SimpleNamespace(name="custom", goal=NadirGoal(), controller=_CustomController()),),
    )
    sat = _sat_with_adcs(state_machine=sm)
    env, dyn, state, solver = _dummy_args()
    with pytest.raises(NotImplementedError, match="Controller '_CustomController'"):
        simulate(sat, env, dyn, state, solver, backend=backend)


@pytest.mark.parametrize("backend", ["C", "Rust"])
@pytest.mark.parametrize(
    "kwargs,match",
    [
        ({"feedback": _CustomFeedback()}, "Feedback '_CustomFeedback'"),
        ({"feedforward": _CustomFeedforward()}, "Feedforward '_CustomFeedforward'"),
        ({"desaturation": _CustomDesaturation()}, "Desaturation '_CustomDesaturation'"),
    ],
)
def test_unsupported_controller_subcomponents_rejected_on_native_backends(backend, kwargs, match):
    ctrl_kwargs = dict(
        feedback=None,
        feedforward=None,
        allocator=None,
        desaturation=None,
    )
    ctrl_kwargs.update(kwargs)
    sat = _sat_with_adcs(controller=type("AttitudeController", (), ctrl_kwargs)())
    env, dyn, state, solver = _dummy_args()
    with pytest.raises(NotImplementedError, match=match):
        simulate(sat, env, dyn, state, solver, backend=backend)


@pytest.mark.parametrize("backend", ["C", "Rust"])
@pytest.mark.parametrize(
    "goal_factory,match",
    [
        (lambda: _CustomGoal(), "Goal '_CustomGoal'"),
        (lambda: VectorGoal([0.0, 0.0, 1.0]), "Goal 'VectorGoal'"),
        (
            lambda: TwoVectorGoal(
                [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
                [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            ),
            "Goal 'TwoVectorGoal'",
        ),
    ],
)
def test_unsupported_goals_rejected_on_native_backends(backend, goal_factory, match):
    sm = SimpleNamespace(
        modes=(SimpleNamespace(name="m", goal=goal_factory(), controller=None),),
    )
    sat = _sat_with_adcs(state_machine=sm)
    env, dyn, state, solver = _dummy_args()
    with pytest.raises(NotImplementedError, match=match):
        simulate(sat, env, dyn, state, solver, backend=backend)


def test_custom_boresight_rejected_on_rust_backend():
    sm = SimpleNamespace(
        modes=(SimpleNamespace(name="nadir", goal=NadirGoal(boresight=[1.0, 0.0, 0.0]), controller=None),),
    )
    sat = _sat_with_adcs(state_machine=sm)
    env, dyn, state, solver = _dummy_args()
    with pytest.raises(NotImplementedError, match="Custom pointing boresight"):
        simulate(sat, env, dyn, state, solver, backend="Rust")


@pytest.mark.parametrize("backend", ["Python", "C", "Rust"])
@pytest.mark.parametrize(
    "mtq_kwargs,match",
    [
        ({"noise": 1e-4}, "non-zero noise"),
        ({"bias": 1e-3}, "non-zero bias"),
        ({"misalignment": (0.01, 0.0, 0.0)}, "non-zero misalignment"),
    ],
)
def test_magnetorquer_imperfections_rejected_on_all_backends(backend, mtq_kwargs, match):
    mtq = Magnetorquer(position=(0.0, 0.0, 0.0), orientation=(1.0, 0.0, 0.0), max_dipole=0.2, **mtq_kwargs)
    sat = _sat_with_adcs(magnetorquers=(mtq,))
    env, dyn, state, solver = _dummy_args()
    with pytest.raises(NotImplementedError, match=match):
        simulate(sat, env, dyn, state, solver, backend=backend)
