"""A latched fault can own the ADCS target until the OBC leaves recovery."""

from pathlib import Path

import numpy as np
import pytest

import GenADCS as g
from GenADCS.backends.python.hardware import ADCSMode, ADCSStateMachine
from GenADCS.backends.python.hardware.OBC_subsystem import (
    FDIR,
    AngularRateMonitor,
    Mode,
    OBCSubsystem,
    StateMachine,
    Telecommand,
    Transition,
)
from GenADCS.backends.shared.simulationresult import SimulationResult

pytestmark = pytest.mark.parametrize("backend", ["Python", "C", "Rust"])


def _run(
    backend: str,
    *,
    protect: bool,
    path: str = "rk4",
    adcs_n: int = 1,
    obc_n: int = 1,
    initial_rate: float = 0.0,
) -> SimulationResult:
    controller = g.AttitudeController(feedback=g.QuaternionPD(kp=0.01, kd=0.009))
    drive = g.AngularRateGoal([0.04, 0.0, 0.0])
    track = g.AngularRateGoal([1.0 / 300.0, 0.0, 0.0])
    modes = [
        ADCSMode("track", controller=controller, goal=track),
        ADCSMode("brake", controller=controller, goal=g.AngularRateGoal(np.zeros(3))),
    ]
    timeline = [(1.0, drive), (2.0, "track"), (3.0, drive), (5.0, "track")]
    if initial_rate:
        timeline.insert(0, (0.0, drive))
    adcs = g.ADCSSubsystem(
        N=adcs_n,
        state_machine=ADCSStateMachine("track", modes, timeline=timeline),
        reaction_wheels=[g.ReactionWheel((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), 0.001, 0.01, 0.1)],
    )
    monitor = AngularRateMonitor(0.00025)
    fdir = (
        FDIR([monitor], "safe", inhibit_adcs_timeline=True) if protect else FDIR([monitor], "safe")
    )
    obc = OBCSubsystem(
        state_machine=StateMachine(
            "run",
            [
                Mode("run", bindings={"adcs": "track"}),
                Mode("safe", bindings={"adcs": "brake"}),
                Mode("recover", bindings={"adcs": "brake"}),
            ],
            [Transition("safe", "recover", Telecommand("resume"))],
        ),
        N=obc_n,
        timeline=[(3.0, "resume")],
        fdir=fdir,
    )
    state = g.State(
        g.AttitudeState(np.array([1.0, 0.0, 0.0, 0.0]), np.array([initial_rate, 0.0, 0.0])),
        g.OrbitalState.from_cartesian([7e6, 0.0, 0.0], [0.0, 7500.0, 0.0], 2461000.5),
        g.WheelMomentumState(wheel_momentum=np.zeros(1)),
    )
    solver: g.Solver | g.CoupledSolver
    if path == "split":
        solver = g.Solver(
            orbital=g.OrbitalSolver(g.KeplerianOrbitalPropagator(1.0)),
            attitude=g.AttitudeSolver(g.RK4AttitudePropagator(1.0)),
            tf=8.0,
            progress=False,
        )
    else:
        step = g.CoupledDOP853Propagator(1.0) if path == "dop853" else g.CoupledRK4Propagator(1.0)
        solver = g.CoupledSolver(step, tf=8.0, progress=False)
    return g.simulate(
        g.Satellite(g.SatelliteGeometry(5.0, 0.1 * np.eye(3)), adcs, obc=obc),
        g.Environment(),
        g.DynamicsConfig(forces=[], torques=[]),
        state,
        solver,
        backend=backend,
        onboard_inputs=g.OnboardInputs(
            attitude="ideal", angular_rate="ideal", wheel_momentum="ideal"
        ),
        resultsformat=g.ResultsFormat(
            N=1, obc_mode=True, adcs_mode=True, goal_rate=True, commanded_wheel_torque=True
        ),
    )


@pytest.mark.parametrize("path", ["rk4", "dop853", "split"])
@pytest.mark.parametrize("protect", [False, True])
def test_fdir_target_and_torque(backend: str, path: str, protect: bool) -> None:
    fields = _run(backend, protect=protect, path=path).satellites["sat_000"].fields
    # Same labels either way. The first second applies 30 µNm along X to the
    # 0.099 kg m² bus. The wheel command at t=1 must use the selected rate.
    assert fields["obc_mode"][1, 0] == fields["adcs_mode"][1, 0] == 1
    target = 0.0 if protect else 0.04
    assert fields["goal_rate"][1, 0] == target
    torque = 0.009 * (target - 30e-6 / 0.099)
    assert fields["commanded_wheel_torque"][1, 0] == pytest.approx(torque, abs=1e-12)
    assert fields["adcs_mode"][2, 0] == (1 if protect else 0)


@pytest.mark.parametrize("adcs_n, obc_n", [(4, 1), (1, 3)])
def test_no_stale_command_on_release(backend: str, adcs_n: int, obc_n: int, tmp_path: Path) -> None:
    # Trip at startup. The OBC releases at t=3. Even if the ADCS next polls
    # at t=4, it must discard all commands through release and accept t=5.
    run = _run(backend, protect=True, adcs_n=adcs_n, obc_n=obc_n, initial_rate=0.00030303)
    saved = SimulationResult.load(run.save(tmp_path / "fault.h5"))
    for result in (run, saved.rerun(backend=backend)):
        fields = result.satellites["sat_000"].fields
        assert fields["obc_mode"][3, 0] == 2
        resume = 8 if adcs_n == 4 else 5
        np.testing.assert_array_equal(fields["goal_rate"][:resume, 0], 0.0)
        assert np.all(fields["commanded_wheel_torque"][:resume, 0] < 0.0)
        assert fields["adcs_mode"][resume, 0] == 0
        assert fields["commanded_wheel_torque"][resume, 0] > 0.0
