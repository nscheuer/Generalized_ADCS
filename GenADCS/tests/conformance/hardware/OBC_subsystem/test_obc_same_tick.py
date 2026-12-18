"""Hardware changes on an OBC poll must survive until explicitly overridden."""

from typing import Any

import numpy as np
import pytest

import GenADCS as g
from GenADCS.backends.python.hardware import (
    FDIR,
    ADCSMode,
    ADCSStateMachine,
    After,
    AngularRateMonitor,
    AttitudeController,
    InFOV,
    Mode,
    OBCStateMachine,
    OBCSubsystem,
    QuaternionPD,
    Telecommand,
    Transition,
)

Q = np.array([1.0, 0.0, 0.0, 0.0])
GOAL = g.AngularRateGoal(np.array([0.0, 0.0, 0.05]))
CUT = {"actuators": {"motor": False}}
MUTE = {"sensors": {"Gyroscope": False}}


def _run(backend: str, solver: str, obc: OBCSubsystem) -> Any:
    """A single wheel about z has a nonzero command whenever it is enabled."""
    mode = ADCSMode(
        "drive",
        controller=AttitudeController(feedback=QuaternionPD(kp=0.001, kd=0.01)),
        goal=GOAL,
    )
    adcs = g.ADCSSubsystem(
        N=2,
        state_machine=ADCSStateMachine(initial=mode.name, modes=[mode]),
        reaction_wheels=[
            g.ReactionWheel((0.0, 0.0, 0.0), (0.0, 0.0, 1.0), 0.001, 0.001, 0.1, name="motor"),
        ],
        sensors=[g.Gyroscope(np.zeros(3), Q, Q, 1.0, 1e-12 * np.eye(3), np.zeros(3))],
    )
    state = g.State(
        g.AttitudeState(Q, np.array([0.0, 0.0, 0.01])),
        g.OrbitalState.from_cartesian((7e6, 0.0, 0.0), (0.0, 7500.0, 0.0), 2461000.5),
        g.WheelMomentumState(wheel_momentum=np.zeros(1)),
    )
    if solver == "split":
        integrator = g.Solver(
            orbital=g.OrbitalSolver(g.KeplerianOrbitalPropagator(0.5)),
            attitude=g.AttitudeSolver(g.RK4AttitudePropagator(0.5)),
            tf=3.0,
            progress=False,
        )
    else:
        prop = g.CoupledRK4Propagator if solver == "rk4" else g.CoupledDOP853Propagator
        integrator = g.CoupledSolver(prop(0.5), tf=3.0, progress=False)
    return (
        g.simulate(
            g.Satellite(g.SatelliteGeometry(4.0, 0.1 * np.eye(3)), adcs=adcs, obc=obc),
            g.Environment(),
            g.DynamicsConfig(forces=[], torques=[]),
            state,
            integrator,
            seed=4,
            backend=backend,
            onboard_inputs=g.OnboardInputs(
                attitude="ideal", angular_rate="ideal", orbit="ideal", wheel_momentum="ideal"
            ),
            resultsformat=g.ResultsFormat(
                N=1,
                obc_mode=True,
                gyroscope_reading=True,
                satellite_rate=True,
                reaction_wheel_torque=True,
            ),
        )
        .satellites["sat_000"]
        .fields
    )


@pytest.mark.parametrize("backend", ["Python", "C", "Rust"])
@pytest.mark.parametrize("solver", ["rk4", "dop853", "split"])
@pytest.mark.parametrize("case", ["boot", "queued", "fault", "bindings", "overwrite"])
def test_only_explicit_device_changes_replace_earlier_ones(
    backend: str, solver: str, case: str
) -> None:
    # The second command only matches after the first one has changed mode.
    # In the fault case, protection defers the startup command to the next poll.
    first, second = {
        "boot": (0.0, 0.0),
        "queued": (0.25, 0.75),
        "fault": (0.0, 0.75),
    }.get(case, (1.0, 1.0))
    command_a = Telecommand("A") if case == "bindings" else Telecommand("A", **CUT)
    command_b = Telecommand("B", **MUTE) if case != "bindings" else Telecommand("B")
    if case == "overwrite":
        command_b = Telecommand("B", actuators={"motor": True})
    mission = OBCStateMachine(
        initial="run",
        modes=[
            Mode("run"),
            Mode("protect"),
            Mode("first", bindings=CUT if case == "bindings" else {}),
            Mode("done", bindings=MUTE if case in ("bindings", "overwrite") else {}),
        ],
        transitions=[Transition("*", "first", command_a), Transition("first", "done", command_b)],
        timeline=[(first, "A")],
    )
    fdir = FDIR([AngularRateMonitor(0.005)], safe_mode="protect") if case == "fault" else None
    obc = OBCSubsystem(state_machine=mission, N=2, timeline=[(second, "B")], fdir=fdir)
    fields = _run(backend, solver, obc)
    cut = 0 if case == "boot" else 2
    assert fields["obc_mode"][cut, 0] == 3
    assert np.isnan(fields["gyroscope_reading"][cut]).all()
    torque = fields["reaction_wheel_torque"][cut, 2]
    if case == "overwrite":
        assert torque > 0.0
    else:
        assert torque == 0.0
        rate = fields["satellite_rate"][:, 2]
        assert rate[cut + 2] == pytest.approx(rate[cut], abs=1e-12)


@pytest.mark.parametrize("backend", ["Python", "C", "Rust"])
@pytest.mark.parametrize("solver", ["rk4", "dop853", "split"])
@pytest.mark.parametrize("by_command", [True, False])
def test_coast_lasts_one_poll_before_direct_visibility(
    backend: str, solver: str, by_command: bool
) -> None:
    # The near-equatorial point is already visible on entry to coast.
    visible = InFOV(0, -61, max_off_nadir_deg=70, goal=GOAL)
    mission = OBCStateMachine(
        initial="run",
        modes=[
            Mode("run"),
            Mode("coast", bindings=CUT),
            Mode("resume", bindings={"actuators": {"motor": True}}),
        ],
        transitions=[
            Transition("run", "coast", Telecommand("STOP") if by_command else After(1.0)),
            Transition("coast", "resume", visible),
        ],
        timeline=[(1.0, "STOP")] if by_command else [],
    )
    fields = _run(backend, solver, OBCSubsystem(state_machine=mission, N=2))
    np.testing.assert_array_equal(fields["obc_mode"][:, 0], [0, 0, 1, 1, 2, 2, 2])
    torque = fields["reaction_wheel_torque"][:, 2]
    assert torque[0] > 0.0 and torque[4] > 0.0
    np.testing.assert_array_equal(torque[2:4], 0.0)
    assert fields["satellite_rate"][4, 2] == pytest.approx(
        fields["satellite_rate"][2, 2], abs=1e-12
    )
