"""Live arrivals use the same OBC, ADCS and fault monitor clocks as scheduled ones."""

from enum import Enum
from typing import Any

import numpy as np
import pytest

from GenADCS import (
    ADCSSubsystem,
    AttitudeState,
    DynamicsConfig,
    Environment,
    Gyroscope,
    OnboardInputs,
    OrbitalState,
    QuaternionGoal,
    ResultsFormat,
    Satellite,
    SatelliteGeometry,
    SimulationResult,
    SimulationSession,
    State,
    simulate,
)
from GenADCS.backends.python.hardware import (
    ADCSMode, ADCSStateMachine, AngularRateMonitor, FDIR, Mode, OBCStateMachine,
    OBCSubsystem, Telecommand, Transition,
)

from ...configuration.conftest import (
    BACKEND_NAMES, assert_identical, load_backend, rich_satellite, run_rich,
)
from .test_decimal_schedule import _solver
from .test_obc_command_paths import BACKENDS, DT, GOAL_A, GOAL_B, IDENTITY, TF


def _inputs(
    backend: str, path: str = "rk4", *, obc: OBCSubsystem | None = None, tf: float = TF
) -> dict[str, Any]:
    gyro = Gyroscope(np.zeros(3), IDENTITY, IDENTITY, 1.0, np.eye(3) * 1e-8, np.zeros(3))
    adcs = ADCSSubsystem(
        N=3, sensors=[gyro],
        state_machine=ADCSStateMachine("idle", [
            ADCSMode("idle", goal=QuaternionGoal(GOAL_A)), ADCSMode("track"),
        ]),
    )
    if obc is None:
        go = Telecommand("GO", goal=QuaternionGoal(GOAL_B), sensors={"Gyroscope": False})
        obc = OBCSubsystem(
            OBCStateMachine("idle", [Mode("idle"), Mode("track", bindings={"adcs": "track"})],
                            [Transition("idle", "track", go)]),
            N=4,
        )
    return dict(
        satellite=Satellite(SatelliteGeometry(10.0, 0.1 * np.eye(3)), adcs, obc=obc),
        environment=Environment(), dynamics=DynamicsConfig(forces=[], torques=[]),
        state=State(
            AttitudeState(IDENTITY, (0.0, 0.0, 0.1)),
            OrbitalState.from_cartesian([7e6, 0.0, 0.0], [0.0, 7500.0, 0.0], 2461041.5),
        ),
        solver=_solver(path, DT, tf), backend=backend, seed=42,
        resultsformat=ResultsFormat(
            obc_mode=True, adcs_mode=True, goal_attitude=True, gyroscope_reading=True,
            satellite_position=True, satellite_velocity=True,
        ),
    )


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("path", ["rk4", "dop853", "split"])
def test_pause_before_dispatch_and_replay(backend, path, tmp_path):
    args = _inputs(backend, path)
    with SimulationSession(**args) as session:
        start = session.advance_to(0.0)
        assert start.time_s == 0.0
        np.testing.assert_array_equal(start.attitude, IDENTITY)
        with pytest.raises(ValueError):
            start.rate[0] = 9.0
        session.send_command("GO", time_s=1.1)
        before = session.advance_to(1.1)
        assert (before.time_s, before.obc_mode) == (2.0, "idle")
        assert session.telemetry.time_s == 2.0
        assert session.advance_to(3.0).obc_mode == "track"
        result = session.finish()

    sat = result.satellites["sat_000"]
    times = np.arange(17) * DT
    np.testing.assert_array_equal(sat.times_s, times)
    np.testing.assert_array_equal(sat.obc_mode[:, 0], times >= 2.0)
    np.testing.assert_array_equal(sat.adcs_mode[:, 0], times >= 2.25)
    expected_goals = np.where(times[:, None] >= 2.25, GOAL_B, GOAL_A)
    np.testing.assert_allclose(sat.goal_attitude, expected_goals, rtol=0, atol=1e-12)
    assert np.isfinite(sat.gyroscope_reading[0:9:3]).all()
    assert np.isnan(sat.gyroscope_reading[9:]).all()
    for field in ("attitude", "rate", "position", "velocity"):
        np.testing.assert_allclose(getattr(before, field), sat.fields["satellite_" + field][8])

    assert args["satellite"].obc.timeline == []
    scheduled = _inputs(backend, path)
    scheduled["satellite"].obc.timeline.append((1.1, "GO"))
    assert_identical(result, simulate(**scheduled))
    loaded = SimulationResult.load(result.save(tmp_path / "live.h5"))
    event, = loaded.configuration["live_commands"]
    assert (event["time_s"], event["command"], event["handled_s"], event["status"]) == (
        1.1, "GO", 2.0, "applied",
    )
    assert loaded.to_inputs()["satellite"].obc.timeline == [(1.1, "GO")]
    assert_identical(result, loaded.rerun())


@pytest.mark.parametrize("name", BACKEND_NAMES)
def test_pauses_preserve_filter_noise_wheels_and_timers(name):
    api = load_backend(name)
    original = run_rich(api, rich_satellite(api))
    with SimulationSession(**original.to_inputs()) as session:
        for t in (0.0, 1.0, 2.0, 3.0):
            snapshot = session.advance_to(t)
            np.testing.assert_allclose(
                snapshot.wheel_momenta, original.satellites["sat_000"].satellite_wheel_momenta[int(t * 2)]
            )
        assert_identical(original, session.finish())


@pytest.mark.parametrize("backend", BACKENDS)
def test_ties_keep_both_schedules_first_then_submission_order(backend):
    states = ["idle", "warm", "armed", "slewing", "tracking"]
    transitions = [
        Transition(a, b, Telecommand(cmd))
        for a, b, cmd in zip(states, states[1:], ("BOOT", "ARM", "GO", "LOCK"))
    ]
    mission = OBCStateMachine("idle", [Mode(s) for s in states], transitions, timeline=[(0.0, "BOOT")])
    obc = OBCSubsystem(mission, timeline=[(0.0, "ARM")])
    with SimulationSession(**_inputs(backend, obc=obc)) as session:
        assert session.advance_to(0.0).obc_mode == "idle"
        for cmd in ("GO", "GO", "LOCK"):
            session.send_command(cmd)
        result = session.finish()
    np.testing.assert_array_equal(result.satellites["sat_000"].obc_mode, 4)
    log = result.configuration["live_commands"]
    assert [e["status"] for e in log] == ["applied", "ignored", "applied"]
    assert [e["handled_s"] for e in log] == [0.0] * 3
    assert log[0]["sequence"] < log[1]["sequence"] < log[2]["sequence"]
    assert_identical(result, result.rerun())


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("tf", [0.5, TF])
def test_rate_fault_preempts_zero_time_command(backend: str, tf: float) -> None:
    mission = OBCStateMachine("idle", [Mode("idle"), Mode("safe")],
                              [Transition("idle", "safe", Telecommand("GO"))])
    obc = OBCSubsystem(mission, N=4, fdir=FDIR([AngularRateMonitor(0.05)], "safe"))
    with SimulationSession(
        **_inputs(backend, obc=obc, tf=tf), onboard_inputs=OnboardInputs(angular_rate="ideal")
    ) as session:
        session.send_command("GO")
        result = session.finish()
    np.testing.assert_array_equal(result.satellites["sat_000"].obc_mode, 1)
    # At the next OBC tick the source is already safe, so GO no longer applies.
    event, = result.configuration["live_commands"]
    expected = ("pending", None) if tf < 1.0 else ("ignored", 1.0)
    assert (event["status"], event["handled_s"]) == expected


@pytest.mark.parametrize("backend", BACKENDS)
def test_invalid_edits_and_cancel_do_not_leak_to_next_session(backend):
    args = _inputs(backend)
    with SimulationSession(**args) as session:
        session.advance_to(1.0)
        with pytest.raises(ValueError):
            session.send_command("unknown")
        for invalid in (0.9, np.inf, np.nan):
            with pytest.raises(ValueError):
                session.send_command("GO", time_s=invalid)
        session.send_command("GO")
    with SimulationSession(**args) as fresh:
        result = fresh.finish()
    np.testing.assert_array_equal(result.satellites["sat_000"].obc_mode, 0)


@pytest.mark.parametrize("backend", BACKENDS)
def test_interleaved_sessions_keep_commands_local_through_last_tick(backend):
    # The last OBC input is at 3 s even though the simulation continues to 3.75 s.
    with SimulationSession(**_inputs(backend, tf=3.75)) as left, SimulationSession(**_inputs(backend)) as right:
        left.send_command("GO", time_s=3.25)
        left.advance_to(1.0)
        right.advance_to(2.0)
        right.send_command("GO")
        assert left.advance_to(3.0).obc_mode == "idle"
        with pytest.raises(ValueError):
            left.advance_to(3.25)
        left.send_command("GO")
        assert left.advance_to(3.0).obc_mode == "idle"
        assert right.advance_to(4.0).obc_mode == "track"
        first = left.finish()
        second = right.finish()

    later, now = first.configuration["live_commands"]
    assert (later["status"], later["handled_s"]) == ("pending", None)
    assert (now["status"], now["handled_s"]) == ("applied", 3.0)
    for result, switch in ((first, 3.0), (second, 2.0)):
        sat = result.satellites["sat_000"]
        np.testing.assert_array_equal(sat.obc_mode[:, 0], sat.times_s >= switch)
        assert_identical(result, result.rerun())


@pytest.mark.parametrize("backend", BACKENDS)
def test_solver_error_reaches_the_waiting_caller(backend):
    args = _inputs(backend)
    args["resultsformat"] = ResultsFormat(magnetic_field=True)
    with SimulationSession(**args) as session:
        with pytest.raises(ValueError, match="magnetic"):
            session.advance_to(1.0)


@pytest.mark.parametrize("backend", BACKENDS)
def test_broadcast_mission_receives_live_command_only_at_selected_satellite(backend, tmp_path):
    args = _inputs(backend)
    shared = args.pop("satellite")
    first = args.pop("state")
    second = State(AttitudeState(IDENTITY, (0.0, 0.0, 0.2)), first.orbit)
    with SimulationSession.for_constellation(
        satellites=shared, states=[first, second], recipient="sat_001", **args
    ) as session:
        snapshot = session.advance_to(1.0)
        np.testing.assert_allclose(snapshot.rate, [0.0, 0.0, 0.2], atol=1e-12)
        session.send_command("GO")
        result = session.finish()

    assert shared.obc.timeline == []
    np.testing.assert_array_equal(result.satellites["sat_000"].obc_mode, 0)
    target = result.satellites["sat_001"]
    np.testing.assert_array_equal(target.obc_mode[:, 0], target.times_s >= 1.0)
    loaded = SimulationResult.load(result.save(tmp_path / "fleet.h5"))
    event, = loaded.configuration["live_commands"]
    assert (event["satellite"], event["handled_s"], event["status"]) == ("sat_001", 1.0, "applied")
    untargeted, targeted = loaded.to_inputs()["satellites"]
    assert untargeted.obc.timeline == []
    assert targeted.obc.timeline == [(1.0, "GO")]
    assert_identical(result, loaded.rerun())


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("path", ["rk4", "dop853", "split"])
def test_command_sent_now_follows_prescheduled_decimal_tick(backend, path):
    # 3 * 0.3 rounds just below 0.9. The scheduled ARM is due at this pause.
    mission = OBCStateMachine(
        "idle", [Mode("idle"), Mode("armed"), Mode("tracking")],
        [Transition("idle", "armed", Telecommand("ARM")),
         Transition("armed", "tracking", Telecommand("GO"))],
        timeline=[(0.9, "ARM")],
    )
    args = _inputs(backend, obc=OBCSubsystem(mission))
    args["solver"] = _solver(path, 0.3, 1.2)
    with SimulationSession(**args) as session:
        assert session.advance_to(0.9).obc_mode == "idle"
        session.send_command("GO")
        result = session.finish()
    np.testing.assert_array_equal(result.satellites["sat_000"].obc_mode[:, 0], [0, 0, 0, 2, 2])
    event, = result.configuration["live_commands"]
    assert event["status"] == "applied"
    assert event["handled_s"] == pytest.approx(0.9)
    assert_identical(result, result.rerun())


@pytest.mark.parametrize("backend", BACKENDS)
def test_string_enum_uses_its_wire_name_for_replay(backend):
    class Command(str, Enum):
        GO = "GO"

    with SimulationSession(**_inputs(backend)) as session:
        session.send_command(Command.GO)
        result = session.finish()
    assert result.configuration["live_commands"][0]["command"] == "GO"
    assert_identical(result, result.rerun())
