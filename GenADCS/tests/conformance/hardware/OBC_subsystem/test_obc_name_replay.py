"""OBC paths survive result storage when their text comes from NumPy or enums."""

from enum import Enum
from pathlib import Path

import numpy as np
import pytest

from GenADCS.backends.shared.simulationresult import SimulationResult

from ...configuration.conftest import BACKEND_NAMES, geometry, load_backend


class _Mode(str, Enum):
    IDLE = "idle"
    ARMED = "armed"


@pytest.mark.parametrize("backend", BACKEND_NAMES)
@pytest.mark.parametrize(
    "initial, target",
    [(np.str_("idle"), np.str_("armed")), (_Mode.IDLE, _Mode.ARMED)],
)
def test_obc_name_replay(backend: str, initial: str, target: str, tmp_path: Path) -> None:
    api = load_backend(backend)
    h = api.hardware
    mission = h.OBCStateMachine(
        initial,
        [h.Mode(initial), h.Mode(target)],
        [h.Transition(initial, target, h.Telecommand("ARM"))],
        timeline=[(0.5, "ARM")],
    )
    obc = h.OBCSubsystem(mission)
    satellite = h.Satellite(geometry(api), h.ADCSSubsystem(), obc=obc)
    state = api.state.State(
        api.state.AttitudeState([1.0, 0.0, 0.0, 0.0], np.zeros(3)),
        api.state.OrbitalState.from_cartesian([7e6, 0, 0], [0, 7500, 0], 2461041.5),
    )
    solver = api.solver.CoupledSolver(
        api.propagation.CoupledRK4Propagator(0.25), tf=1.0, progress=False
    )
    run = api.simulate(
        satellite,
        api.env.Environment(),
        api.config.DynamicsConfig(forces=[], torques=[]),
        state,
        solver,
        backend=api.backend,
        resultsformat=api.ResultsFormat(N=1, obc_mode=True),
    )
    loaded = SimulationResult.load(run.save(tmp_path / "modes.h5"))
    restored = loaded.to_inputs()["satellite"].obc.state_machine
    assert restored.initial == "idle"
    assert [mode.name for mode in restored.modes] == ["idle", "armed"]
    assert restored.transitions[0].source == "idle"
    assert restored.transitions[0].target == "armed"
    for result in (run, loaded.rerun()):
        sat = result.satellites["sat_000"]
        np.testing.assert_array_equal(sat.fields["obc_mode"][:, 0], sat.times_s >= 0.5)


@pytest.mark.parametrize("backend", BACKEND_NAMES)
def test_optional_mode_paths_use_plain_text(backend: str) -> None:
    h = load_backend(backend).hardware
    group = h.Mode(
        "group",
        submodes=[h.Mode(np.str_("idle"))],
        initial_submode=np.str_("idle"),
        duration=1.0,
        auto_target=_Mode.ARMED,
    )
    assert type(group.initial_submode) is str and group.initial_submode == "idle"
    assert type(group.auto_target) is str and group.auto_target == "armed"
