"""The first OBC decision sees the initial ADCS mode's prior, before any reading."""

import numpy as np
import pytest

from GenADCS import (
    ADCSSubsystem,
    AttitudeSolver,
    AttitudeState,
    CoupledDOP853Propagator,
    CoupledRK4Propagator,
    CoupledSolver,
    DynamicsConfig,
    Environment,
    KeplerianOrbitalPropagator,
    OrbitalSolver,
    OrbitalState,
    ResultsFormat,
    RK4AttitudePropagator,
    Satellite,
    SatelliteGeometry,
    Solver,
    State,
    WheelMomentumState,
    simulate,
)
from GenADCS.backends.python.hardware import (
    ADCSMode,
    ADCSStateMachine,
    AttitudeController,
    QuaternionPD,
    ReactionWheel,
)
from GenADCS.backends.python.hardware.ADCS_subsystem import (
    AttitudeMEKF,
    AttitudeQUEST,
    AttitudeREQUEST,
    AttitudeTRIAD,
)
from GenADCS.backends.python.hardware.ADCS_subsystem.goals import (
    AngularRateGoal,
    NadirGoal,
    QuaternionGoal,
)
from GenADCS.backends.python.hardware.ADCS_subsystem.sensors import Gyroscope
from GenADCS.backends.python.hardware.OBC_subsystem import (
    FDIR,
    ACEAbove,
    ACEBelow,
    ACEMonitor,
    CovarianceAbove,
    Mode,
    OBCSubsystem,
    RateErrorAbove,
    RateErrorBelow,
    StateMachine,
    Transition,
)

BACKENDS = ("Python", "C", "Rust")
SOLVERS = ("split", "rk4", "dop853")
IDENTITY = np.array([1.0, 0.0, 0.0, 0.0])


def _solver(path: str) -> CoupledSolver | Solver:
    if path == "split":
        return Solver(
            orbital=OrbitalSolver(KeplerianOrbitalPropagator(0.25)),
            attitude=AttitudeSolver(RK4AttitudePropagator(0.25)),
            tf=0.5,
            progress=False,
        )
    prop = CoupledRK4Propagator(0.25) if path == "rk4" else CoupledDOP853Propagator(0.25)
    return CoupledSolver(prop, tf=0.5, progress=False)


def _yaw(angle: float) -> np.ndarray:
    return np.array([np.cos(angle / 2), 0.0, 0.0, np.sin(angle / 2)])


def _startup(backend: str, path: str, source: str, guard: str, truth: float):
    zero = np.zeros(3)
    prior = AttitudeMEKF(_yaw(0.4), zero, 1e-3 * np.eye(6), 1e-10)
    inherited = prior if source == "inherited" else None
    if source == "override":
        inherited = AttitudeMEKF(IDENTITY, zero, 1e-6 * np.eye(6), 1e-10)
    selected = prior if source in ("mode", "override", "binding", "timeline") else None
    if source == "quest":
        selected = AttitudeQUEST()
    goal = QuaternionGoal(IDENTITY)
    track = ADCSMode(
        "track",
        goal=goal,
        controller=AttitudeController(feedback=QuaternionPD(kp=0.01, kd=0.0)),
        estimator=selected,
        sensors={"*": False},
    )
    adcs = ADCSSubsystem(
        reaction_wheels=[ReactionWheel((0.0, 0.0, 0.0), (0.0, 0.0, 1.0), 1e-4, 0.01, 0.1)],
        sensors=[Gyroscope(zero, IDENTITY, IDENTITY, 1.0, 1e-8 * np.eye(3), zero)],
        estimator=inherited,
        state_machine=ADCSStateMachine(
            initial="coast" if source in ("binding", "timeline") else "track",
            modes=[ADCSMode("coast", goal=goal, sensors={"*": False}), track],
            timeline=[(0.0, "track")] if source == "timeline" else [],
        ),
    )
    triggers = {"high": ACEAbove(0.3), "low": ACEBelow(0.3), "trace": CovarianceAbove(0.003)}
    monitor = guard == "monitor"
    obc = OBCSubsystem(
        state_machine=StateMachine(
            initial="track",
            modes=[
                Mode("track", bindings={"adcs": "coast" if source == "timeline" else "track"}),
                Mode("safe", bindings={"adcs": "coast"}),
            ],
            transitions=[] if monitor else [Transition("track", "safe", triggers[guard])],
        ),
        fdir=FDIR([ACEMonitor(0.3)], safe_mode="safe") if monitor else None,
    )
    orbit = OrbitalState.from_cartesian(
        position=(7e6, 0.0, 0.0), velocity=(0.0, 7500.0, 0.0), julian_date=2_461_000.5
    )
    result = simulate(
        Satellite(SatelliteGeometry(4.0, 0.1 * np.eye(3)), adcs=adcs, obc=obc),
        Environment(),
        DynamicsConfig(),
        State(AttitudeState(_yaw(truth), zero), orbit, WheelMomentumState(wheel_momentum=[0.0])),
        _solver(path),
        backend=backend,
        resultsformat=ResultsFormat(obc_mode=True, commanded_wheel_torque=True),
    )
    return result.satellites["sat_000"].fields


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("path", SOLVERS)
@pytest.mark.parametrize(
    ("source", "guard", "safe"),
    [
        ("mode", "high", True),
        ("mode", "low", False),
        ("mode", "monitor", True),
        ("mode", "trace", True),
        ("binding", "low", False),
        ("timeline", "low", False),
        ("override", "high", True),
        ("override", "trace", True),
        ("inherited", "high", True),
        ("quest", "high", False),
    ],
)
def test_first_obc_guard_uses_selected_prior(
    backend: str, path: str, source: str, guard: str, safe: bool
) -> None:
    # True errors straddle 0.3 rad. The MEKF prior is 0.4 rad, trace(P) = 0.006.
    # Cold QUEST starts at identity and cannot command before acquisition.
    for truth in (0.1, -0.8):
        fields = _startup(backend, path, source, guard, truth)
        np.testing.assert_array_equal(fields["obc_mode"][:, 0], [int(safe)] * 3)
        # With zero rates, the single Z wheel gets kp times the yaw half-angle sine.
        expected = 0.0 if safe or source == "quest" else 0.01 * np.sin(0.2)
        assert fields["commanded_wheel_torque"][0, 0] == pytest.approx(expected, abs=1e-12)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("path", SOLVERS)
def test_first_obc_guard_without_any_estimator_uses_truth(backend: str, path: str) -> None:
    for truth, safe in ((0.1, False), (-0.8, True)):
        fields = _startup(backend, path, "none", "high", truth)
        assert fields["obc_mode"][0, 0] == int(safe)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("path", SOLVERS)
@pytest.mark.parametrize("source", ["quest", "triad", "request", "prior", "rate", "fixed"])
def test_rate_guards_need_an_attitude_only_for_moving_free_roll(
    backend: str, path: str, source: str
) -> None:
    # At +X moving along +Y, free-roll nadir from identity takes orbit
    # normal +Z to body +X. A hidden 60 degree yaw would rotate the rate by
    # 60 degrees and create a spurious error 2*omega*sin(30 deg) = omega.
    omega = 7500.0 / 7e6
    rate = np.array([omega, 0.0, 0.0])
    zero = np.zeros(3)
    estimator = {
        "quest": AttitudeQUEST(),
        "triad": AttitudeTRIAD(),
        "request": AttitudeREQUEST(),
        "prior": AttitudeMEKF(IDENTITY, rate, 1e-3 * np.eye(6), 1e-10),
    }.get(source, AttitudeQUEST())
    goal = (
        AngularRateGoal(rate) if source == "rate" else NadirGoal(constrain_roll=source == "fixed")
    )
    track = ADCSMode("track", goal=goal, estimator=estimator, sensors={"*": False})
    adcs = ADCSSubsystem(
        sensors=[Gyroscope(zero, IDENTITY, IDENTITY, 1.0, 1e-8 * np.eye(3), zero)],
        state_machine=ADCSStateMachine(initial="track", modes=[track]),
    )
    obc = OBCSubsystem(
        state_machine=StateMachine(
            initial="wait",
            modes=[Mode(name, bindings={"adcs": "track"}) for name in ("wait", "low", "high")],
            transitions=[
                Transition("wait", "low", RateErrorBelow(omega / 2)),
                Transition("wait", "high", RateErrorAbove(omega / 2)),
            ],
        )
    )
    orbit = OrbitalState.from_cartesian(
        position=(7e6, 0.0, 0.0), velocity=(0.0, 7500.0, 0.0), julian_date=2_461_000.5
    )
    # Fixed roll maps +Z to -Y. Rate-only and the valid prior match +X.
    # Without a fix neither comparison may fire on any tick.
    expected = {"prior": 1, "rate": 1, "fixed": 2}.get(source, 0)
    for yaw in (0.0, np.pi / 3):
        result = simulate(
            Satellite(SatelliteGeometry(4.0, 0.1 * np.eye(3)), adcs=adcs, obc=obc),
            Environment(),
            DynamicsConfig(),
            State(AttitudeState(_yaw(yaw), rate), orbit),
            _solver(path),
            backend=backend,
            resultsformat=ResultsFormat(obc_mode=True),
        )
        modes = result.satellites["sat_000"].fields["obc_mode"]
        np.testing.assert_array_equal(modes[:, 0], [expected] * 3)
