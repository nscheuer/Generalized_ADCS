"""Shared setup records must describe the physical input, regardless of its wrapper."""

import json
from types import ModuleType

import numpy as np
import pytest

import GenADCS
from GenADCS import (
    ADCSSubsystem,
    AttitudeState,
    CoupledRK4Propagator,
    CoupledSolver,
    DynamicsConfig,
    Environment,
    OrbitalState,
    Satellite,
    SatelliteGeometry,
    State,
)
from GenADCS.backends.python.hardware import ADCSMode, ADCSStateMachine
from GenADCS.backends.python.hardware.ADCS_subsystem import goals
from GenADCS.backends.python.hardware.ADCS_subsystem.state_machine import GoalTable
from GenADCS.backends.shared.goal_records import SPECS, lower_goal

X = (1.0, 0.0, 0.0)
Y = (0.0, 1.0, 0.0)
Z = (0.0, 0.0, 1.0)
Q = (1.0, 0.0, 0.0, 0.0)


def test_all_goal_records_are_portable(goals_api: ModuleType) -> None:
    pairs = (
        (goals_api.NoGoal(), (0,)),
        (goals_api.NadirGoal(X, True), (1, X, True)),
        (goals_api.ZenithGoal(), (2, Z, False)),
        (goals_api.AlongTrackGoal(), (3, Z, False)),
        (goals_api.CrossTrackGoal(), (4, Z, False)),
        (goals_api.VelocityGoal(), (5, Z, False)),
        (goals_api.SunGoal(Y, True, roll_reference="orbit_normal"), (6, Y, True, "orbit_normal")),
        (goals_api.CoordinateGoal(1, 2, 3), (7, 1.0, 2.0, 3.0, Z, False)),
        (goals_api.CoordinateFMCGoal(1, 2, 3, 4, 5), (8, 1.0, 2.0, 3.0, 4.0, 5.0, True)),
        (goals_api.QuaternionGoal(Q, X), (9, Q, X)),
        (goals_api.AngularRateGoal(Y), (10, Y)),
        (goals_api.VectorGoal(Y), (11, Y, Z, None, None, False)),
        (goals_api.TwoVectorGoal((X, Y), (Y, Z)), (12, X, Y, Y, Z)),
        (goals_api.BFieldGoal(), (13, Z, False)),
        (goals_api.AntiBFieldGoal(), (14, Z, False)),
        (goals_api.PerpBFieldGoal(), (15, Z, False)),
    )
    assert len(pairs) == len(SPECS)
    for obj, expected in pairs:
        record = lower_goal(obj)
        assert SPECS[record.kind].name == type(obj).__name__
        assert json.dumps(record) == json.dumps(expected)


def test_register_fixed_roll_without_calling_reference(monkeypatch: pytest.MonkeyPatch) -> None:
    def unexpected(*args: object) -> None:
        raise AssertionError("reference() requires a real simulation state")

    # Both correspondences specify an identity rotation.
    for goal in (goals.VectorGoal(Z, constrain_roll=True), goals.TwoVectorGoal((X, Y), (X, Y))):
        monkeypatch.setattr(goal, "reference", unexpected)
        table = GoalTable()
        index = table.register(goal)
        np.testing.assert_allclose(table.params[index][:4], Q, atol=1e-15)


def test_goal_record_does_not_alias_its_source() -> None:
    source = np.array(Y)
    goal = goals.QuaternionGoal(Q, source)
    snapshot = lower_goal(goal)
    source[:] = Z
    assert snapshot == (9, Q, Y)


@pytest.mark.parametrize("backend", ("Python", "C", "Rust"))
@pytest.mark.parametrize("field", ("roll_reference", "_boresight", "rate"))
def test_simulation_rejects_missing_goal_fields(backend: str, field: str) -> None:
    goal = goals.QuaternionGoal(Q) if field == "rate" else goals.SunGoal()
    delattr(goal, field)
    machine = ADCSStateMachine("track", [ADCSMode("track", goal=goal)])
    sat = Satellite(SatelliteGeometry(10.0, np.eye(3)), ADCSSubsystem(state_machine=machine))
    initial = State(
        AttitudeState(np.asarray(Q), np.zeros(3)),
        OrbitalState.from_cartesian([7e6, 0, 0], [0, 7500, 0], 2461000.5),
    )
    with pytest.raises(ValueError, match=field):
        # The optional estimator_models parameter is untyped and unused here.
        GenADCS.simulate(  # pyright: ignore[reportUnknownMemberType]
            sat,
            Environment(),
            DynamicsConfig(),
            initial,
            CoupledSolver(CoupledRK4Propagator(1.0), tf=1.0, progress=False),
            backend=backend,
        )
