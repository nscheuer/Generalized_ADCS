"""Mission labels must follow runtime targets and only supported causes."""

from pathlib import Path
from typing import Any

import numpy as np
import pytest
from matplotlib.figure import Figure

import GenADCS as g
from GenADCS.backends.python.hardware import ADCSMode, ADCSStateMachine
from GenADCS.backends.python.hardware.OBC_subsystem import (
    FDIR,
    ACEMonitor,
    Completion,
    FDIRTriggered,
    Mode,
    OBCSubsystem,
    StateMachine,
    Telecommand,
    Transition,
)
from GenADCS.backends.shared.plotting.plot import OBCModePlot


@pytest.mark.parametrize("sibling", [False, True])
def test_only_automatic_targets_prefer_the_sibling(sibling: bool) -> None:
    children = [Mode("idle", duration=2.0, auto_target="safe"), Mode("done", duration=2.0)]
    if sibling:
        children.append(Mode("safe"))
    sm = StateMachine(
        "run",
        [Mode("run", submodes=children), Mode("safe")],
        [Transition("run.done", "safe", Completion())],
    )
    diagram = sm.to_puml()
    target = "run_safe" if sibling else "safe"
    assert f"run_idle --> {target} : completion" in diagram
    assert "run_done --> safe : completion" in diagram


@pytest.mark.parametrize("backend", ["Python", "C", "Rust"])
@pytest.mark.parametrize(
    ("command", "fault", "label"),
    [(False, True, "FDIR"), (True, False, "TC: ABORT"), (True, True, "Switch")],
)
def test_saved_mode_plot_with_named_wheel(
    backend: str, command: bool, fault: bool, label: str, tmp_path: Path
) -> None:
    sm = StateMachine(
        "run",
        [
            Mode("run", submodes=[Mode("track")]),
            Mode("safe", bindings={"actuators": {"w": False}}),
        ],
        [Transition("run", "safe", Telecommand("ABORT"))],
    )
    obc = OBCSubsystem(
        state_machine=sm,
        timeline=[(1.0, "ABORT")] if command else [],
        fdir=FDIR([ACEMonitor(0.1, duration=1.0)], safe_mode="safe") if fault else None,
    )
    wheel = g.ReactionWheel((0.0, 0.0, 0.0), (0.0, 0.0, 1.0), 0.001, 0.001, 0.1, name="w")
    goal = g.QuaternionGoal(np.array([1.0, 1.0, 0.0, 0.0]) / np.sqrt(2.0))
    adcs = g.ADCSSubsystem(
        reaction_wheels=[wheel],
        state_machine=ADCSStateMachine("track", [ADCSMode("track", goal=goal)]),
    )
    result = g.simulate(
        g.Satellite(g.SatelliteGeometry(1.0, np.eye(3)), adcs, obc=obc),
        g.Environment(),
        g.DynamicsConfig(forces=[], torques=[]),
        g.State(
            g.AttitudeState(np.array([1.0, 0.0, 0.0, 0.0]), np.zeros(3)),
            g.OrbitalState.from_cartesian((7e6, 0.0, 0.0), (0.0, 7500.0, 0.0), 2461000.5),
            g.InternalState(np.zeros(1)),
        ),
        g.CoupledSolver(g.CoupledRK4Propagator(0.5), tf=1.5, progress=False),
        backend=backend,
        onboard_inputs=g.OnboardInputs(attitude="ideal"),
        resultsformat=g.ResultsFormat(obc_mode=True),
    )
    for source in (result, g.SimulationResult.load(result.save(tmp_path / "mission.h5"))):
        ax: Any = Figure().subplots()
        plot: Any = OBCModePlot()
        plot.draw(ax, [source], None)
        assert [tick.get_text() for tick in ax.get_yticklabels()] == ["run.track", "safe"]
        assert [annotation.get_text() for annotation in ax.texts] == [label]


def _mode_labels(backend: str, obc: OBCSubsystem, step_s: float, tf_s: float) -> list[str]:
    goal = g.QuaternionGoal(np.array([1.0, 1.0, 0.0, 0.0]) / np.sqrt(2.0))
    adcs = g.ADCSSubsystem(state_machine=ADCSStateMachine("track", [ADCSMode("track", goal=goal)]))
    result = g.simulate(
        g.Satellite(g.SatelliteGeometry(1.0, np.eye(3)), adcs, obc=obc),
        g.Environment(),
        g.DynamicsConfig(forces=[], torques=[]),
        g.State(
            g.AttitudeState(np.array([1.0, 0.0, 0.0, 0.0]), np.zeros(3)),
            g.OrbitalState.from_cartesian((7e6, 0.0, 0.0), (0.0, 7500.0, 0.0), 2461000.5),
        ),
        g.CoupledSolver(g.CoupledRK4Propagator(step_s), tf=tf_s, progress=False),
        backend=backend,
        onboard_inputs=g.OnboardInputs(attitude="ideal"),
        resultsformat=g.ResultsFormat(obc_mode=True),
    )
    ax: Any = Figure().subplots()
    plot: Any = OBCModePlot()
    plot.draw(ax, [result], None)
    return [annotation.get_text() for annotation in ax.texts]


@pytest.mark.parametrize("backend", ["Python", "C", "Rust"])
def test_command_executed_at_a_later_poll_keeps_its_label(backend: str) -> None:
    # The OBC polls every 1 s; the command at 0.3 s acts at the 1.0 s poll,
    # several samples after it was scheduled.
    sm = StateMachine(
        "run", [Mode("run"), Mode("safe")], [Transition("run", "safe", Telecommand("ABORT"))]
    )
    obc = OBCSubsystem(state_machine=sm, timeline=[(0.3, "ABORT")], N=4)
    assert _mode_labels(backend, obc, 0.25, 2.0) == ["TC: ABORT"]


@pytest.mark.parametrize("backend", ["Python", "C", "Rust"])
@pytest.mark.parametrize(("monitor", "label"), [("ace", "FDIR: ace"), (None, "FDIR")])
def test_fdir_transition_and_safe_mode_name_the_fault_once(
    backend: str, monitor: str | None, label: str
) -> None:
    sm = StateMachine(
        "run", [Mode("run"), Mode("safe")], [Transition("run", "safe", FDIRTriggered(monitor))]
    )
    obc = OBCSubsystem(
        state_machine=sm, fdir=FDIR([ACEMonitor(0.1, duration=1.0, name="ace")], safe_mode="safe")
    )
    assert _mode_labels(backend, obc, 0.5, 2.0) == [label]
