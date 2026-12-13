"""GoalList switches pointing goals at the scheduled steps on every backend.

Each backend runs the same coupled RK4 simulation and is checked against rows
worked out by hand, not against another backend:

- The run starts at ``JD0 = 2461041.5`` (2026-01-01 00:00 UTC) with
  ``dt = 1 s``. Row ``k`` is elapsed time ``k`` s, and the ADCS state machine
  applies every schedule entry with ``elapsed >= t_i`` on each ADCS tick.
- Schedule ``{JD0 - 5 s: A, JD0 + 2 s: B, JD0 + 2.5 s: C}``: A was set before
  the start and is active at row 0; B fires at row 2 (2 >= 2); C fires at
  row 3, the first row at or after 2.5 s. Rows: ``A A B C C C C``.
- With an ADCS tick every 2 steps, the machine only runs at rows 0, 2, 4, 6
  and holds its goal in between. ``{2.5 s: B, 3.5 s: C}`` are then both due at
  row 4 and apply in time order, so B is never active. Tick rows 0, 2, 4, 6:
  ``A A C C``.

The 0.2.2 switching test (two goals, switch 30 s after a start of 0.22 J2000
centuries) is ported with an exact row. 0.2.2's centuries are on TT, so the
0.2.2 start, 0.22 centuries = JD 2459580.5 TT (2022-01-01 00:00 TT), is
2021-12-31 23:58:50.816 UTC (TT - UTC = 32.184 s + 37 leap seconds = 69.184 s).
The run starts at that UTC epoch and the switch lands on row 30.
"""

from datetime import datetime
from importlib import import_module
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

JD0 = 2461041.5
SECOND_DAY = 1.0 / 86400.0
SECOND_CENTURY = 1.0 / (86400.0 * 36525.0)
QA = np.array([1.0, 0.0, 0.0, 0.0])
QB = np.array([0.0, 1.0, 0.0, 0.0])
QC = np.array([0.0, 0.0, 1.0, 0.0])


@pytest.fixture(params=("python", "cpp", "rust"), ids=lambda name: name)
def backend(request: Any) -> SimpleNamespace:
    name = request.param
    try:
        sim_mod = import_module(f"GenADCS.backends.{name}.simulate")
        return SimpleNamespace(
            name=name,
            simulate=sim_mod.simulate,
            ResultsFormat=sim_mod.ResultsFormat,
            config=import_module(f"GenADCS.backends.{name}.config"),
            environment=import_module(f"GenADCS.backends.{name}.environment"),
            hardware=import_module(f"GenADCS.backends.{name}.hardware"),
            goals=import_module(f"GenADCS.backends.{name}.hardware.ADCS_subsystem.goals"),
            propagation=import_module(f"GenADCS.backends.{name}.propagation"),
            solver=import_module(f"GenADCS.backends.{name}.solver"),
            state=import_module(f"GenADCS.backends.{name}.state"),
        )
    except ImportError as exc:
        pytest.fail(f"build the {name} backend before conformance tests: {exc}")


def _controller(hw: Any) -> Any:
    return hw.AttitudeController(
        feedback=hw.MRPFeedbackLinearized(kp=0.5 * np.eye(3), kd=0.2 * np.eye(3)),
        feedforward=hw.Passthrough(),
        allocator=hw.L2Allocator(),
        desaturation=hw.NoDesaturation(),
    )


def _run(b: SimpleNamespace, adcs_sm: Any, *, jd0: float, tf: float, adcs_n: int = 1) -> Any:
    hw = b.hardware
    env = b.environment.Environment(
        planetary_body=b.environment.Earth(), magnetic_field=b.environment.IGRF14()
    )
    mu = env.planetary_body.gravitational_parameter
    radius = 7_000_000.0
    speed = float(np.sqrt(mu / radius))
    state = b.state.State(
        b.state.AttitudeState([1.0, 0.0, 0.0, 0.0], [0.01, -0.02, 0.015]),
        b.state.OrbitalState.from_cartesian([radius, 0.0, 0.0], [0.0, speed, 0.0], jd0),
        b.state.InternalState(wheel_momentum=np.zeros(3)),
    )
    wheels = [hw.ReactionWheel(np.zeros(3), axis, 1e-4, 0.05, 0.5) for axis in np.eye(3)]
    adcs = hw.ADCSSubsystem(N=adcs_n, reaction_wheels=wheels, state_machine=adcs_sm)
    sat = hw.Satellite(hw.SatelliteGeometry(12.0, np.diag([0.13, 0.10, 0.05])), adcs=adcs)
    dyn = b.config.DynamicsConfig()
    solver = b.solver.Solver(
        dynamics=dyn,
        coupled=b.solver.CoupledSolver(b.propagation.CoupledRK4Propagator(1.0), tf=tf),
    )
    fmt = b.ResultsFormat(
        adcs_goal=True,
        goal_attitude=True,
        commanded_wheel_torque=True,
        satellite_attitude=True,
    )
    result = b.simulate(sat, env, dyn, state, solver, resultsformat=fmt, seed=0)
    return result.satellites["sat_000"]


def _goal_rows(sat: Any) -> np.ndarray:
    return np.asarray(sat.fields["goal_attitude"], dtype=np.float64)


def _assert_rows(sat: Any, expected: list[np.ndarray]) -> None:
    rows = _goal_rows(sat)
    assert rows.shape == (len(expected), 4)
    np.testing.assert_array_equal(rows, np.vstack(expected))


def test_julian_date_schedule_switches_on_hand_rows(backend: SimpleNamespace) -> None:
    g = backend.goals
    gl = backend.hardware.GoalList(
        {
            JD0 - 5.0 * SECOND_DAY: g.QuaternionGoal(QA),
            JD0 + 2.0 * SECOND_DAY: g.QuaternionGoal(QB),
            JD0 + 2.5 * SECOND_DAY: g.QuaternionGoal(QC),
        },
        time_units="julian_date",
    )
    sat = _run(backend, gl.adcs_state_machine(_controller(backend.hardware), JD0), jd0=JD0, tf=6.0)
    _assert_rows(sat, [QA, QA, QB, QC, QC, QC, QC])


def test_absolute_schedule_just_after_tick_waits_for_next_tick(backend: SimpleNamespace) -> None:
    # 400 microseconds is about ten Julian-date steps at this epoch.
    # The new goal is still in the future when the ADCS runs at t = 2 s.
    a, b = backend.goals.QuaternionGoal(QA), backend.goals.QuaternionGoal(QB)
    gl = backend.hardware.GoalList(
        {JD0: a, JD0 + 2.0004 * SECOND_DAY: b}, time_units="julian_date"
    )
    assert gl.get_active_goal(JD0 + 2.0 * SECOND_DAY) is a
    sat = _run(backend, gl.adcs_state_machine(_controller(backend.hardware), JD0), jd0=JD0, tf=4.0)
    _assert_rows(sat, [QA, QA, QA, QB, QB])


def test_relative_schedule_switches_on_hand_rows(backend: SimpleNamespace) -> None:
    g = backend.goals
    gl = backend.hardware.GoalList(
        {2.5: g.QuaternionGoal(QC), 0.0: g.QuaternionGoal(QA), 2.0: g.QuaternionGoal(QB)}
    )
    sat = _run(backend, gl.adcs_state_machine(_controller(backend.hardware)), jd0=JD0, tf=6.0)
    _assert_rows(sat, [QA, QA, QB, QC, QC, QC, QC])


def test_switches_wait_for_adcs_tick(backend: SimpleNamespace) -> None:
    g = backend.goals
    gl = backend.hardware.GoalList(
        {0.0: g.QuaternionGoal(QA), 2.5: g.QuaternionGoal(QB), 3.5: g.QuaternionGoal(QC)}
    )
    sat = _run(
        backend, gl.adcs_state_machine(_controller(backend.hardware)), jd0=JD0, tf=6.0, adcs_n=2
    )
    # Checked on the ADCS tick rows (0, 2, 4, 6) only. Between ticks Python and
    # C++ record the held goal, while Rust records no goal (NaN); that is a
    # recording difference of the ADCS loop, independent of GoalList.
    rows = _goal_rows(sat)
    assert rows.shape == (7, 4)
    np.testing.assert_array_equal(rows[::2], np.vstack([QA, QA, QC, QC]))


def test_goal_list_equals_hand_written_state_machine(backend: SimpleNamespace) -> None:
    hw = backend.hardware
    g = backend.goals
    a, b, c = g.QuaternionGoal(QA), g.QuaternionGoal(QB), g.QuaternionGoal(QC)
    gl = hw.GoalList(
        {JD0 - 5.0 * SECOND_DAY: a, JD0 + 2.0 * SECOND_DAY: b, JD0 + 2.5 * SECOND_DAY: c},
        time_units="julian_date",
    )
    from_list = _run(
        backend, gl.adcs_state_machine(_controller(hw), JD0, mode_name="point"), jd0=JD0, tf=6.0
    )
    by_hand = _run(
        backend,
        hw.ADCSStateMachine(
            initial="point",
            modes=[hw.ADCSMode(name="point", goal=a, controller=_controller(hw))],
            timeline=[(2.0, b), (2.5, c)],
        ),
        jd0=JD0,
        tf=6.0,
    )
    for field in ("adcs_goal", "goal_attitude", "commanded_wheel_torque", "satellite_attitude"):
        np.testing.assert_array_equal(
            np.asarray(from_list.fields[field]), np.asarray(by_hand.fields[field]), err_msg=field
        )
    # The schedule changes the commanded torque, so the check is not vacuous.
    torque = np.asarray(from_list.fields["commanded_wheel_torque"])
    assert not np.allclose(torque[2], torque[3])


@pytest.mark.parametrize("key", ("centuries", "datetime"))
def test_022_switch_lands_on_row_30(backend: SimpleNamespace, key: str) -> None:
    g = backend.goals
    # 0.22 J2000 centuries = 2022-01-01 00:00 TT = 2021-12-31 23:58:50.816 UTC
    start = 2459580.5 - 69.184 * SECOND_DAY
    if key == "centuries":
        schedule = {0.22: g.QuaternionGoal(QA), 0.22 + 30.0 * SECOND_CENTURY: g.QuaternionGoal(QB)}
    else:
        schedule = {
            datetime(2021, 12, 31, 23, 58, 50, 816000): g.QuaternionGoal(QA),
            datetime(2021, 12, 31, 23, 59, 20, 816000): g.QuaternionGoal(QB),
        }
    gl = backend.hardware.GoalList(schedule, time_units="centuries")
    sat = _run(backend, gl.adcs_state_machine(_controller(backend.hardware), start), jd0=start, tf=60.0)
    _assert_rows(sat, [QA] * 30 + [QB] * 31)
