"""ACE persistence follows each monitor across the OBC modes in its scope."""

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


def _solver(path: str) -> g.Solver | g.CoupledSolver:
    if path == "split":
        return g.Solver(
            orbital=g.OrbitalSolver(g.KeplerianOrbitalPropagator(0.5)),
            attitude=g.AttitudeSolver(g.RK4AttitudePropagator(0.5)),
            tf=9.0,
            progress=False,
        )
    prop = g.CoupledDOP853Propagator(0.5) if path == "dop853" else g.CoupledRK4Propagator(0.5)
    return g.CoupledSolver(prop, tf=9.0, progress=False)


def _modes(backend: str, obc: OBCSubsystem, path: str = "rk4") -> np.ndarray:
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
        _solver(path),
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


@pytest.mark.parametrize("path", ["rk4", "dop853", "split"])
@pytest.mark.parametrize("scope", [None, ("first", "second")])
def test_continuous_error_trips_even_if_modes_alternate(
    backend: str, path: str, scope: tuple[str, ...] | None
) -> None:
    obc = OBCSubsystem(
        state_machine=StateMachine(
            initial="first",
            modes=[Mode("first"), Mode("second"), Mode("safe")],
            transitions=[
                Transition("first", "second", After(1.0)),
                Transition("second", "first", After(1.0)),
            ],
        ),
        fdir=FDIR([ACEMonitor(0.1, duration=2.0, modes=scope)], safe_mode="safe"),
    )
    # The same high error persists from t=0. FDIR wins over the return at t=2.
    np.testing.assert_array_equal(_modes(backend, obc, path), [0] * 2 + [1] * 2 + [2] * 15)


def test_monitor_starts_at_first_in_scope_sample(backend: str) -> None:
    obc = OBCSubsystem(
        state_machine=StateMachine(
            initial="boot",
            modes=[Mode("boot"), Mode("first"), Mode("second"), Mode("safe")],
            transitions=[
                Transition("boot", "first", After(1.0)),
                Transition("first", "second", After(1.0)),
            ],
        ),
        fdir=FDIR([ACEMonitor(0.1, duration=2.0, modes=("first", "second"))], safe_mode="safe"),
    )
    # FDIR checks boot at 1 s and first at 1.5 s. Its window ends at 3.5 s.
    np.testing.assert_array_equal(_modes(backend, obc), [0] * 2 + [1] * 2 + [2] * 3 + [3] * 12)


def test_same_tick_excursion_resets_only_the_monitor_that_left_scope(backend: str) -> None:
    obc = OBCSubsystem(
        state_machine=StateMachine(
            initial="mission.track",
            modes=[
                Mode("mission", submodes=[Mode("track"), Mode("pause")]),
                Mode("safe"),
                Mode("early"),
            ],
            transitions=[
                Transition("mission.track", "mission.pause", Telecommand("pause")),
                Transition("mission.pause", "mission.track", Telecommand("resume")),
            ],
        ),
        timeline=[(1.0, "pause"), (1.0, "resume")],
        fdir=FDIR(
            [
                ACEMonitor(0.1, duration=2.0, modes=("mission.track",), target_mode="early"),
                ACEMonitor(0.1, duration=3.0, modes=("mission",), name="parent"),
            ],
            safe_mode="safe",
        ),
    )
    # The track timer restarts at 1.5 s, while the parent timer reaches 3 s first.
    np.testing.assert_array_equal(_modes(backend, obc), [0] * 6 + [2] * 13)


def test_reject_unsupported_third_mode_level_before_execution(backend: str) -> None:
    inhibit = Mode("inhibit")
    run = Mode("run", submodes=[Mode("mission", submodes=[inhibit])])
    obc = OBCSubsystem(
        state_machine=StateMachine(
            initial="drive",
            modes=[Mode("drive"), run],
            transitions=[Transition("drive", "run", After(2.0))],
        )
    )
    with pytest.raises(ValueError, match=r"two mode levels.*run\.mission\.inhibit"):
        _modes(backend, obc)


@pytest.mark.parametrize("unknown", ["trakc", "mission.*", "*"])
@pytest.mark.parametrize("include_valid", [False, True])
def test_rejects_unmatched_monitor_mode(backend: str, unknown: str, include_valid: bool) -> None:
    scope = ("mission.track", unknown) if include_valid else (unknown,)
    obc = OBCSubsystem(
        state_machine=StateMachine(
            initial="mission.track",
            modes=[Mode("mission", submodes=[Mode("track")]), Mode("safe")],
        ),
        fdir=FDIR([ACEMonitor(0.1, modes=scope)], safe_mode="safe"),
    )
    with pytest.raises(ValueError, match="ACEMonitor.modes") as exc:
        _modes(backend, obc)
    assert unknown in str(exc.value)
