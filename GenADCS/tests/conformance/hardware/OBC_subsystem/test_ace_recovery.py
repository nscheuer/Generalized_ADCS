"""An ACE debounce window can span normal submodes, but never a latched fault."""

import numpy as np
import pytest

import GenADCS as g
from GenADCS.backends.python.hardware import ADCSMode, ADCSStateMachine
from GenADCS.backends.python.hardware.ADCS_subsystem.goals import QuaternionGoal
from GenADCS.backends.python.hardware.OBC_subsystem import (
    FDIR,
    ACEMonitor,
    After,
    Mode,
    OBCSubsystem,
    StateMachine,
    Telecommand,
    Transition,
)

pytestmark = pytest.mark.parametrize("backend", ["Python", "C", "Rust"])


def _modes(backend: str, obc: OBCSubsystem) -> np.ndarray:
    # No actuators. The fixed spacecraft misses the tracking goal by pi/2
    # and meets the safe-mode goal exactly.
    identity = np.array([1.0, 0.0, 0.0, 0.0])
    track = np.array([1.0, 1.0, 0.0, 0.0]) / np.sqrt(2.0)
    adcs = g.ADCSSubsystem(
        state_machine=ADCSStateMachine(
            initial="track",
            modes=[
                ADCSMode("track", goal=QuaternionGoal(track)),
                ADCSMode("safe", goal=QuaternionGoal(identity)),
            ],
        )
    )
    result = g.simulate(
        g.Satellite(g.SatelliteGeometry(1.0, np.eye(3)), adcs, obc=obc),
        g.Environment(),
        g.DynamicsConfig(forces=[], torques=[]),
        g.State(
            g.AttitudeState(identity, np.zeros(3)),
            g.OrbitalState.from_cartesian((7e6, 0.0, 0.0), (0.0, 7500.0, 0.0), 2461000.5),
        ),
        g.CoupledSolver(g.CoupledRK4Propagator(0.5), tf=9.0, progress=False),
        backend=backend,
        onboard_inputs=g.OnboardInputs(attitude="ideal"),
        resultsformat=g.ResultsFormat(obc_mode=True),
    )
    return result.satellites["sat_000"].fields["obc_mode"][:, 0]


@pytest.mark.parametrize("command", [False, True])
def test_recovery_needs_a_new_window(backend: str, command: bool) -> None:
    track = Mode("track", bindings={"adcs": "track"})
    safe = Mode("safe", bindings={"adcs": "safe"})
    recover = Telecommand("resume") if command else After(4.0)
    obc = OBCSubsystem(
        state_machine=StateMachine(
            initial="mission.track",
            modes=[Mode("mission", submodes=[track, safe])],
            transitions=[Transition("mission.safe", "mission.track", recover)],
        ),
        timeline=[(6.0, "resume")] if command else [],
        fdir=FDIR(
            [ACEMonitor(0.1, duration=2.0, modes=("mission.track",))], safe_mode="mission.safe"
        ),
    )
    # Trips at 2 s. Recovery follows the 6 s monitor check, so the next
    # window starts at 6.5 s and cannot trip before 8.5 s.
    np.testing.assert_array_equal(_modes(backend, obc), [0] * 4 + [1] * 8 + [0] * 5 + [1] * 2)


def test_parent_window_survives_normal_submode_switch(backend: str) -> None:
    obc = OBCSubsystem(
        state_machine=StateMachine(
            initial="mission.first",
            modes=[Mode("mission", submodes=[Mode("first"), Mode("second")]), Mode("safe")],
            transitions=[Transition("mission.first", "mission.second", After(1.0))],
        ),
        fdir=FDIR([ACEMonitor(0.1, duration=2.0, modes=("mission",))], safe_mode="safe"),
    )
    # The 1 s switch does not interrupt the two seconds of high error.
    np.testing.assert_array_equal(_modes(backend, obc), [0] * 2 + [1] * 2 + [2] * 15)
