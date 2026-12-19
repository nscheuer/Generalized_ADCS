"""Exercise independent flight inputs through the OBC and controller at real ticks."""

from dataclasses import replace

import numpy as np
import pytest

import GenADCS as g
from GenADCS.backends.python.hardware import ADCSMode, ADCSStateMachine
from GenADCS.backends.python.hardware.OBC_subsystem import (
    ACEAbove,
    After,
    AltitudeAbove,
    Mode,
    OBCSubsystem,
    RateAbove,
    StateMachine,
    Transition,
)

IDENTITY = np.array([1.0, 0.0, 0.0, 0.0])
DT = 0.25
pytestmark = [
    pytest.mark.parametrize("backend", ["Python", "C", "Rust"]),
    pytest.mark.parametrize("path", ["rk4", "split", "dop853"]),
]


def _solver(path: str) -> g.CoupledSolver | g.Solver:
    if path == "split":
        return g.Solver(
            orbital=g.OrbitalSolver(g.KeplerianOrbitalPropagator(DT)),
            attitude=g.AttitudeSolver(g.RK4AttitudePropagator(DT)),
            tf=2 * DT,
            progress=False,
        )
    propagator = g.CoupledRK4Propagator(DT) if path == "rk4" else g.CoupledDOP853Propagator(DT)
    return g.CoupledSolver(propagator, tf=2 * DT, progress=False)


def _run(
    backend: str,
    path: str,
    adcs: g.ADCSSubsystem,
    machine: StateMachine,
    inputs: g.OnboardInputs,
    fields: g.ResultsFormat,
) -> dict[str, np.ndarray]:
    sat = g.Satellite(
        g.SatelliteGeometry(4.0, 0.1 * np.eye(3)), adcs, obc=OBCSubsystem(state_machine=machine)
    )
    state = g.State(
        g.AttitudeState(IDENTITY, np.zeros(3)),
        g.OrbitalState.from_cartesian((7e6, 0.0, 0.0), (0.0, 7500.0, 0.0), 2461000.5),
        g.WheelMomentumState(wheel_momentum=np.zeros(len(adcs.reaction_wheels))),
    )
    result = g.simulate(
        sat,
        g.Environment(),
        g.DynamicsConfig(),
        state,
        _solver(path),
        backend=backend,
        onboard_inputs=inputs,
        resultsformat=fields,
    )
    return result.satellites["sat_000"].fields


@pytest.mark.parametrize("ideal", [False, True])
def test_altitude_uses_selected_orbit_at_start_and_later(
    backend: str, path: str, ideal: bool
) -> None:
    # The physical altitude is 622 km. The receiver is off and the prior puts
    # the spacecraft at 822 km. Neither crosses 700 km during this half second.
    receiver = g.GNSS(np.eye(6), np.zeros(6))
    receiver.enabled = False
    adcs = g.ADCSSubsystem(
        sensors=[receiver],
        orbit_estimator=g.OrbitEKF(
            np.array([7.2e6, 0.0, 0.0]), np.array([0.0, 7500.0, 0.0]), np.eye(6), np.zeros((6, 6))
        ),
        use_estimated_orbit=ideal,  # The explicit policy overrides the legacy switch.
    )
    machine = StateMachine(
        initial="start",
        modes=[Mode("start"), Mode("high"), Mode("confirmed")],
        transitions=[
            Transition("start", "high", AltitudeAbove(700_000.0)),
            Transition("high", "confirmed", AltitudeAbove(700_000.0)),
        ],
    )
    fields = _run(
        backend,
        path,
        adcs,
        machine,
        g.OnboardInputs(orbit="ideal" if ideal else "estimated"),
        g.ResultsFormat(obc_mode=True, estimated_position=True, satellite_position=True),
    )
    np.testing.assert_array_equal(fields["obc_mode"][:, 0], [0, 0, 0] if ideal else [1, 2, 2])
    assert fields["estimated_position"][0, 0] == pytest.approx(7.2e6)
    assert fields["satellite_position"][0, 0] == pytest.approx(7e6)


@pytest.mark.parametrize("ideal_attitude", [False, True])
@pytest.mark.parametrize("ideal_rate", [False, True])
def test_feedback_and_guards_select_attitude_and_rate_independently(
    backend: str, path: str, ideal_attitude: bool, ideal_rate: bool
) -> None:
    # The stationary plant starts at the goal. The filter believes it has
    # +0.4 rad yaw and +0.01 rad/s spin. No sensor can alter these priors.
    prior = np.array([np.cos(0.2), 0.0, 0.0, np.sin(0.2)])
    track = ADCSMode(
        "track",
        goal=g.QuaternionGoal(IDENTITY),
        controller=g.AttitudeController(feedback=g.QuaternionPD(kp=0.01, kd=0.1)),
        estimator=g.AttitudeMEKF(prior, np.array([0.0, 0.0, 0.01]), 1e-4 * np.eye(6), 1e-10),
        sensors={"*": False},
    )
    adcs = g.ADCSSubsystem(
        sensors=[g.Gyroscope(np.zeros(3), IDENTITY, IDENTITY, 1.0, 1e-8 * np.eye(3), np.zeros(3))],
        reaction_wheels=[g.ReactionWheel((0, 0, 0), (0, 0, 1), 1e-4, 0.01, 0.1)],
        state_machine=ADCSStateMachine("track", [track]),
    )
    machine = StateMachine(
        initial="start",
        modes=[Mode(name) for name in ("start", "both", "attitude", "rate")],
        transitions=[
            Transition("start", "both", ACEAbove(0.2) & RateAbove(0.005)),
            Transition("start", "attitude", ACEAbove(0.2)),
            Transition("start", "rate", RateAbove(0.005)),
        ],
    )
    inputs = g.OnboardInputs(
        attitude="ideal" if ideal_attitude else "estimated",
        angular_rate="ideal" if ideal_rate else "estimated",
        wheel_momentum="ideal",
    )
    fields = _run(
        backend,
        path,
        adcs,
        machine,
        inputs,
        g.ResultsFormat(obc_mode=True, commanded_wheel_torque=True),
    )
    mode = {(False, False): 1, (False, True): 2, (True, False): 3, (True, True): 0}
    assert fields["obc_mode"][0, 0] == mode[ideal_attitude, ideal_rate]
    # Z-axis rotation eliminates gyroscopic compensation. PD gives +Kp sin(yaw/2) - Kd spin.
    expected = (0.0 if ideal_attitude else 0.01 * np.sin(0.2)) - (0.0 if ideal_rate else 0.001)
    assert fields["commanded_wheel_torque"][0, 0] == pytest.approx(expected, abs=1e-13)


def test_nadir_control_resumes_on_first_fix_before_obc_can_use_it(backend: str, path: str) -> None:
    controller = g.AttitudeController(feedback=g.QuaternionPD(kp=0.01, kd=0.1))
    # Both modes request the same control. Only the GNSS enable mask changes.
    modes = [
        ADCSMode(name, goal=g.NadirGoal(), controller=controller, sensors={"*": enabled})
        for name, enabled in (("off", False), ("on", True))
    ]
    adcs = g.ADCSSubsystem(
        sensors=[g.GNSS(1e-10 * np.eye(6), np.zeros(6))],
        orbit_estimator=g.OrbitGNSS(),
        reaction_wheels=[
            g.ReactionWheel((0, 0, 0), tuple(axis), 1e-4, 0.02, 0.1) for axis in np.eye(3)
        ],
        state_machine=ADCSStateMachine("off", modes, timeline=[(DT, "on")]),
    )
    machine = StateMachine(
        initial="wait",
        modes=[Mode("wait"), Mode("high")],
        transitions=[Transition("wait", "high", AltitudeAbove(500_000.0))],
    )
    fields = _run(
        backend,
        path,
        adcs,
        machine,
        g.OnboardInputs(
            attitude="ideal", angular_rate="ideal", wheel_momentum="ideal", on_missing="inhibit"
        ),
        g.ResultsFormat(obc_mode=True, commanded_wheel_torque=True, estimated_position=True),
    )
    # The first receiver sample is at DT. The controller consumes it
    # immediately, whereas the OBC reads the previous tick's solution.
    np.testing.assert_array_equal(fields["obc_mode"][:, 0], [0, 0, 1])
    assert np.isnan(fields["estimated_position"][0]).all()
    assert np.isfinite(fields["estimated_position"][1]).all()
    np.testing.assert_array_equal(fields["commanded_wheel_torque"][0], 0.0)
    assert np.linalg.norm(fields["commanded_wheel_torque"][1]) > 1e-3


def test_gravity_gradient_waits_for_navigation(backend: str, path: str) -> None:
    # Even without direction sensors, prediction needs an orbit. The same
    # estimator remains active when the OBC switches the receiver on.
    adcs = g.ADCSSubsystem(
        sensors=[g.GNSS(1e-10 * np.eye(6), np.zeros(6))],
        orbit_estimator=g.OrbitGNSS(),
        estimator=g.AttitudeMEKF(
            IDENTITY,
            np.zeros(3),
            1e-4 * np.eye(6),
            1e-10,
            disturbance_torques=("gravity_gradient",),
        ),
    )
    machine = StateMachine(
        initial="off",
        modes=[
            Mode("off", bindings={"sensors": {"*": False}}),
            Mode("on", bindings={"sensors": {"*": True}}),
        ],
        transitions=[Transition("off", "on", After(DT))],
    )
    requested = g.ResultsFormat(estimated_rate=True, estimated_position=True)
    for inputs in (g.OnboardInputs(), g.OnboardInputs(on_missing="inhibit")):
        fields = _run(backend, path, adcs, machine, inputs, requested)
        for name in ("estimated_position", "estimated_rate"):
            assert np.isnan(fields[name][0]).all()
            assert np.isfinite(fields[name][1:]).all()

    # Strict mode still catches a missing source at configuration time.
    with pytest.raises(ValueError, match="(?i)estimator needs orbit"):
        _run(
            backend,
            path,
            replace(adcs, orbit_estimator=None),
            machine,
            g.OnboardInputs(),
            g.ResultsFormat(estimated_rate=True),
        )
