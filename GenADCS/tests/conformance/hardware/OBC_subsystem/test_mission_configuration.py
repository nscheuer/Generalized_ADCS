"""Mission definitions are fixed at construction. OBC command schedules are editable."""

from enum import Enum
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from GenADCS.backends.shared.simulationresult import SimulationResult

from ...configuration.conftest import BACKEND_NAMES, geometry, load_backend


@pytest.fixture(params=tuple(BACKEND_NAMES))
def api(request):
    return load_backend(request.param)


def test_obc_definition_is_read_only(api):
    h = api.hardware
    submodes = [h.Mode("dwell")]
    idle = h.Mode("idle", submodes=submodes, duration=4.0)
    modes = [idle, h.Mode("safe")]
    command = h.Telecommand("STOP")
    transition = h.Transition("idle", "safe", command)
    transitions = [transition]
    machine = h.OBCStateMachine("idle", modes, transitions)
    monitor = h.AngularRateMonitor(1.0)
    monitors = [monitor]
    fdir = h.FDIR(monitors=monitors, safe_mode="safe")
    conditions = [h.MissionTimeAfter(1.0), h.InEclipse()]
    trigger = h.And(conditions)

    for source, items in (
        (submodes, idle.submodes),
        (modes, machine.modes),
        (transitions, machine.transitions),
        (monitors, fdir.monitors),
        (conditions, trigger.triggers),
    ):
        assert isinstance(items, tuple)
        with pytest.raises(AttributeError):
            items.append(items[0])
        source.clear()
    assert [m.name for m in machine.modes] == ["idle", "safe"]
    assert machine.modes[0].submodes[0].name == "dwell"
    assert machine.transitions[0].target == "safe"
    assert fdir.monitors[0].max_rate == 1.0
    assert len(trigger.triggers) == 2

    for obj, field, value in (
        (machine, "initial", "safe"),
        (machine, "modes", [idle]),
        (machine, "transitions", []),
        (idle, "duration", 2.0),
        (transition, "target", "idle"),
        (command, "command", "GO"),
        (fdir, "safe_mode", "idle"),
        (monitor, "max_rate", 0.5),
    ):
        with pytest.raises(AttributeError):
            setattr(obj, field, value)


def test_binding_and_hardware_masks_do_not_alias_inputs(api):
    h = api.hardware
    sensors = {"gyro": True}
    bindings = {"adcs": "track", "sensors": sensors}
    mode = h.Mode("nominal", bindings=bindings)
    command = h.Telecommand("GO", sensors=sensors)
    adcs_mode = h.ADCSMode("track", sensors=sensors)
    bindings["adcs"] = "idle"
    sensors["gyro"] = False

    assert mode.bindings["adcs"] == "track"
    with pytest.raises(TypeError):
        mode.bindings["adcs"] = "idle"
    for mask in (mode.bindings["sensors"], command.sensors, adcs_mode.sensors):
        assert mask["gyro"] is True
        with pytest.raises(TypeError):
            mask["gyro"] = False


def test_adcs_schedule_is_part_of_the_fixed_definition(api):
    h = api.hardware
    modes = [h.ADCSMode("idle"), h.ADCSMode("track")]
    schedule = [(1.0, "track")]
    machine = h.ADCSStateMachine("idle", modes, timeline=schedule)
    modes.clear()
    schedule.clear()
    assert isinstance(machine.modes, tuple)
    assert [m.name for m in machine.modes] == ["idle", "track"]
    assert machine.timeline == ((1.0, "track"),)
    with pytest.raises(AttributeError):
        machine.initial = "track"
    with pytest.raises(AttributeError):
        machine.modes[0].reset_estimator = True


def _scenario(api, adcs, obc):
    satellite = api.hardware.Satellite(geometry(api), adcs, obc=obc)
    state = api.state.State(
        api.state.AttitudeState(np.array([1.0, 0.0, 0.0, 0.0]), np.zeros(3)),
        api.state.OrbitalState.from_cartesian([7e6, 0.0, 0.0], [0.0, 7500.0, 0.0], 2461041.5),
    )
    solver = api.solver.CoupledSolver(api.propagation.CoupledRK4Propagator(0.25), tf=4.0, progress=False)
    return satellite, state, solver


@pytest.mark.parametrize("when", [0.0, 1.1])
def test_equal_times_keep_mission_then_subsystem_order(api, when):
    """Signed zeros are the same instant. Both schedules must preserve ties."""
    h = api.hardware
    mission = h.OBCStateMachine(
        "idle", [h.Mode("idle"), h.Mode("armed"), h.Mode("track")],
        [h.Transition("idle", "armed", h.Telecommand("ARM")),
         h.Transition("armed", "track", h.Telecommand("GO"))],
    )
    obc = h.OBCSubsystem(mission)
    same_time = -0.0 if when == 0.0 else when
    # Deliberately add the subsystem command first. GO needs ARM to have fired.
    obc.timeline.append((same_time, "GO"))
    mission.timeline.append((when, "ARM"))
    adcs = h.ADCSSubsystem(state_machine=h.ADCSStateMachine(
        "idle", [h.ADCSMode("idle"), h.ADCSMode("a"), h.ADCSMode("b")],
        timeline=[(when, "a"), (same_time, "b")],
    ))
    satellite, state, solver = _scenario(api, adcs, obc)
    result = api.simulate(
        satellite, api.env.Environment(), api.config.DynamicsConfig(forces=[], torques=[]),
        state, solver, backend=api.backend,
        resultsformat=api.ResultsFormat(N=1, obc_mode=True, adcs_mode=True),
    )
    sat = result.satellites["sat_000"]
    expected = np.where(np.arange(17) * 0.25 >= when, 2, 0)
    np.testing.assert_array_equal(sat.obc_mode[:, 0], expected)
    np.testing.assert_array_equal(sat.adcs_mode[:, 0], expected)


@pytest.mark.parametrize("owner", ["machine", "obc"])
def test_edit_commands_between_runs(api, owner, tmp_path):
    """An OBC tick each second sends a mode to the next 0.75 s ADCS tick."""
    h = api.hardware
    adcs = h.ADCSSubsystem(
        N=3, state_machine=h.ADCSStateMachine("idle", [h.ADCSMode("idle"), h.ADCSMode("track")])
    )
    machine = h.OBCStateMachine(
        "a", [h.Mode("a", bindings={"adcs": "idle"}), h.Mode("b", bindings={"adcs": "track"})],
        [h.Transition("a", "b", h.Telecommand("GO"))],
    )
    obc = h.OBCSubsystem(machine, N=4)
    satellite, state, solver = _scenario(api, adcs, obc)
    schedule = (machine if owner == "machine" else obc).timeline
    schedule.append((1.1, "GO"))
    with pytest.raises(ValueError):
        schedule.extend([(0.0, "GO"), (np.nan, "GO")])
    with pytest.raises(ValueError):
        schedule[0] = (-1.0, "GO")
    assert list(schedule) == [(1.1, "GO")]

    def check_switch(obc_s, adcs_s):
        result = api.simulate(
            satellite, api.env.Environment(), api.config.DynamicsConfig(forces=[], torques=[]),
            state, solver, backend=api.backend,
            resultsformat=api.ResultsFormat(N=1, obc_mode=True, adcs_mode=True),
        )
        sat = result.satellites["sat_000"]
        times = np.arange(17) * 0.25
        np.testing.assert_array_equal(sat.times_s, times)
        np.testing.assert_array_equal(sat.obc_mode[:, 0], times >= obc_s)
        np.testing.assert_array_equal(sat.adcs_mode[:, 0], times >= adcs_s)
        return result

    first = check_switch(2.0, 2.25)
    schedule[0] = (2.1, "GO")
    check_switch(3.0, 3.0)

    # Saving after rescheduling still records the first run's inputs.
    loaded = SimulationResult.load(first.save(tmp_path / "commands.h5"))
    saved_obc = loaded.to_inputs()["satellite"].obc
    saved = saved_obc.state_machine if owner == "machine" else saved_obc
    assert saved.timeline == [(1.1, "GO")]
    with pytest.raises(TypeError):
        saved_obc.state_machine.modes[0].bindings["adcs"] = "track"
    with pytest.raises(ValueError):
        saved.timeline.append((np.nan, "GO"))
    replay = loaded.rerun().satellites["sat_000"]
    for field in ("obc_mode", "adcs_mode"):
        np.testing.assert_array_equal(getattr(replay, field), getattr(first.satellites["sat_000"], field))


class _Command(str, Enum):
    ARM = "ARM"


@pytest.mark.parametrize("name", [np.str_("ARM"), _Command.ARM])
def test_command_text_survives_replay(api: SimpleNamespace, name: str, tmp_path: Path) -> None:
    """Construction and edits preserve the command value even when str(name) differs."""
    h = api.hardware
    machine = h.OBCStateMachine(
        "idle",
        [h.Mode("idle"), h.Mode("armed")],
        [h.Transition("idle", "armed", h.Telecommand(name))],
        timeline=[(0.5, name)],
    )
    obc = h.OBCSubsystem(machine)
    obc.timeline.append((1.0, name))
    for owner in (machine, obc):
        assert type(owner.timeline[0][1]) is str and owner.timeline[0][1] == "ARM"
        with pytest.raises(ValueError):
            owner.timeline[0] = (0.0, 1)
    satellite, state, solver = _scenario(api, h.ADCSSubsystem(), obc)
    result = api.simulate(
        satellite,
        api.env.Environment(),
        api.config.DynamicsConfig(forces=[], torques=[]),
        state,
        solver,
        backend=api.backend,
        resultsformat=api.ResultsFormat(N=1, obc_mode=True),
    )
    loaded = SimulationResult.load(result.save(tmp_path / "commands.h5"))
    for source in (result, loaded.rerun()):
        samples = source.satellites["sat_000"]
        np.testing.assert_array_equal(samples.fields["obc_mode"][:, 0], samples.times_s >= 0.5)


def test_schedule_owns_and_validates_edits(api):
    h = api.hardware
    source = [(3.0, "LATE")]
    mission = h.OBCStateMachine("idle", [h.Mode("idle")], timeline=source)
    obc = h.OBCSubsystem(mission, timeline=source)
    source.clear()
    obc.timeline.insert(0, (1.0, "FIRST"))
    assert mission.timeline == [(3.0, "LATE")]
    with pytest.raises(ValueError):
        obc.timeline[:] = [(2.0, "OK"), (3.0, "")]
    with pytest.raises(TypeError):
        obc.timeline += [(4.0, "EXTRA")]
    assert obc.timeline == [(1.0, "FIRST"), (3.0, "LATE")]
    obc.timeline[:] = [(2.0, "SECOND")]
    assert obc.timeline == [(2.0, "SECOND")]
    obc.timeline.clear()
    assert obc.timeline == []


def test_callback_edit_applies_to_the_next_run_only():
    """A Python control callback can edit the schedule after preparation."""
    from GenADCS.backends.python.hardware.ADCS_subsystem.controllers.custom import CustomController

    from .test_obc_command_paths import (
        ADCSSubsystem, GOAL_A, GOAL_B, QuaternionGoal, _goal_rows, _run, _switch_telecommand, _wheels,
    )

    obc = _switch_telecommand(
        {"adcs": QuaternionGoal(tuple(GOAL_A))}, {"adcs": QuaternionGoal(tuple(GOAL_B))},
        switch_s=20.0,  # Beyond the four-second run.
    )

    def schedule_once(inputs, state, wheel_torque, magnetic_dipole):
        if len(obc.timeline) == 1:
            obc.timeline.append((1.0, "GO"))

    adcs = ADCSSubsystem(reaction_wheels=_wheels(), controller=CustomController.from_python(schedule_once))
    first = _goal_rows(_run("Python", "coupled_rk4", adcs, obc))
    assert obc.timeline[-1] == (1.0, "GO")
    np.testing.assert_allclose(first, np.tile(GOAL_A, (len(first), 1)), rtol=0, atol=1e-12)

    second = _goal_rows(_run("Python", "coupled_rk4", adcs, obc))
    # With a 0.25 s step, row 4 is the first tick at or after 1.0 s.
    np.testing.assert_allclose(second[:4], first[:4], rtol=0, atol=1e-12)
    np.testing.assert_allclose(second[4:], np.tile(GOAL_B, (len(second) - 4, 1)), rtol=0, atol=1e-12)
