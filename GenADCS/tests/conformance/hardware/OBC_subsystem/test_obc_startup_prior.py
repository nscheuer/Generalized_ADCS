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
    OnboardInputs,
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
    AltitudeAbove,
    AngularRateMonitor,
    CovarianceAbove,
    HoldFor,
    MissionTimeAfter,
    Mode,
    OBCSubsystem,
    RateAbove,
    RateBelow,
    RateErrorAbove,
    RateErrorBelow,
    StateMachine,
    Transition,
    Trigger,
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
    if source == "none":
        inputs = OnboardInputs(attitude="ideal", angular_rate="ideal", wheel_momentum="ideal")
    elif source == "quest":
        inputs = OnboardInputs(wheel_momentum="ideal", on_missing="inhibit")
    else:
        inputs = OnboardInputs(wheel_momentum="ideal")
    result = simulate(
        Satellite(SatelliteGeometry(4.0, 0.1 * np.eye(3)), adcs=adcs, obc=obc),
        Environment(),
        DynamicsConfig(),
        State(AttitudeState(_yaw(truth), zero), orbit, WheelMomentumState(wheel_momentum=[0.0])),
        _solver(path),
        backend=backend,
        onboard_inputs=inputs,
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
    # Cold QUEST has no attitude and cannot command before acquisition.
    for truth in (0.1, -0.8):
        fields = _startup(backend, path, source, guard, truth)
        np.testing.assert_array_equal(fields["obc_mode"][:, 0], [int(safe)] * 3)
        # With zero rates, the single Z wheel gets kp times the yaw half-angle sine.
        expected = 0.0 if safe or source == "quest" else 0.01 * np.sin(0.2)
        assert fields["commanded_wheel_torque"][0, 0] == pytest.approx(expected, abs=1e-12)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("path", SOLVERS)
def test_first_obc_guard_without_any_estimator_uses_explicit_ideal_attitude(
    backend: str, path: str
) -> None:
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
    # No gyro is enabled. Knowing the target rate (even a fixed one)
    # cannot supply the missing measured rate for the comparison.
    expected = 1 if source == "prior" else 0
    for yaw in (0.0, np.pi / 3):
        result = simulate(
            Satellite(SatelliteGeometry(4.0, 0.1 * np.eye(3)), adcs=adcs, obc=obc),
            Environment(),
            DynamicsConfig(),
            State(AttitudeState(_yaw(yaw), rate), orbit),
            _solver(path),
            backend=backend,
            onboard_inputs=OnboardInputs(orbit="ideal", on_missing="inhibit"),
            resultsformat=ResultsFormat(obc_mode=True),
        )
        modes = result.satellites["sat_000"].fields["obc_mode"]
        np.testing.assert_array_equal(modes[:, 0], [expected] * 3)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("path", SOLVERS)
@pytest.mark.parametrize(
    "guard", [RateAbove, RateBelow, RateErrorAbove, RateErrorBelow, AngularRateMonitor]
)
def test_obc_rate_guards_use_active_estimator(
    backend: str,
    path: str,
    guard: type[RateAbove | RateBelow | RateErrorAbove | RateErrorBelow | AngularRateMonitor],
) -> None:
    # The selected mode overrides an inherited, faster prior. With no samples
    # and no torques the spherical body's estimated rate stays at its prior.
    threshold = 2 / 64
    target = 3 / 64
    z = np.array([0.0, 0.0, 1.0])
    zero = np.zeros(3)
    condition = guard(threshold)
    obc = OBCSubsystem(
        state_machine=StateMachine(
            initial="start",
            modes=[Mode(n, bindings={"adcs": "track"}) for n in ("start", "safe")],
            transitions=[]
            if isinstance(condition, AngularRateMonitor)
            else [Transition("start", "safe", condition)],
        ),
        fdir=FDIR([condition], safe_mode="safe")
        if isinstance(condition, AngularRateMonitor)
        else None,
    )
    orbit = OrbitalState.from_cartesian(
        position=(7e6, 0.0, 0.0), velocity=(0.0, 7500.0, 0.0), julian_date=2_461_000.5
    )
    for prior in (1 / 128, target):
        mode = ADCSMode(
            "track",
            goal=AngularRateGoal(z * target),
            estimator=AttitudeMEKF(IDENTITY, z * prior, 1e-3 * np.eye(6), 1e-10),
            sensors={"*": False},
        )
        adcs = ADCSSubsystem(
            sensors=[Gyroscope(zero, IDENTITY, IDENTITY, 1.0, 1e-8 * np.eye(3), zero)],
            estimator=AttitudeMEKF(IDENTITY, z * 0.1, 1e-3 * np.eye(6), 1e-10),
            state_machine=ADCSStateMachine(initial="track", modes=[mode]),
        )
        value = abs(prior - target) if guard in (RateErrorAbove, RateErrorBelow) else prior
        trips = value < threshold if guard in (RateBelow, RateErrorBelow) else value > threshold
        # Both the true speed and true tracking error cross their respective
        # thresholds between runs. Neither changes the available onboard rate.
        for truth in (-1 / 64, target):
            result = simulate(
                Satellite(SatelliteGeometry(4.0, 0.1 * np.eye(3)), adcs=adcs, obc=obc),
                Environment(),
                DynamicsConfig(),
                State(AttitudeState(IDENTITY, z * truth), orbit),
                _solver(path),
                backend=backend,
                resultsformat=ResultsFormat(obc_mode=True, satellite_rate=True),
            )
            satellite = result.satellites["sat_000"]
            assert satellite.obc_mode is not None and satellite.satellite_rate is not None
            np.testing.assert_array_equal(satellite.obc_mode[:, 0], [int(trips)] * 3)
            np.testing.assert_allclose(satellite.satellite_rate[:, 2], truth, atol=1e-14)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("path", SOLVERS)
@pytest.mark.parametrize("source", [AttitudeQUEST, AttitudeTRIAD, AttitudeREQUEST])
@pytest.mark.parametrize("enabled", [False, True])
def test_rate_observation_before_attitude_fix(
    backend: str,
    path: str,
    source: type[AttitudeQUEST | AttitudeTRIAD | AttitudeREQUEST],
    enabled: bool,
) -> None:
    # No direction sensors. The OBC runs before the first gyro sample.
    # At t=0 the body rate is unavailable, even if the spacecraft is spinning.
    zero = np.zeros(3)
    z = np.array([0.0, 0.0, 1.0])
    mode = ADCSMode(
        "observe", goal=AngularRateGoal(zero), estimator=source(), sensors={"*": enabled}
    )
    adcs = ADCSSubsystem(
        sensors=[Gyroscope(zero, IDENTITY, IDENTITY, 1.0, 1e-14 * np.eye(3), zero)],
        state_machine=ADCSStateMachine(initial="observe", modes=[mode]),
    )
    obc = OBCSubsystem(
        state_machine=StateMachine(
            initial="wait",
            modes=[Mode(n, bindings={"adcs": "observe"}) for n in ("wait", "low", "high")],
            transitions=[
                Transition("wait", "low", RateBelow(0.02)),
                Transition("wait", "high", RateAbove(0.02)),
            ],
        )
    )
    orbit = OrbitalState.from_cartesian((7e6, 0, 0), (0, 7500.0, 0), 2_461_000.5)
    for rate, expected in ((0.0, 1), (0.04, 2)):
        result = simulate(
            Satellite(SatelliteGeometry(4.0, 0.1 * np.eye(3)), adcs=adcs, obc=obc),
            Environment(),
            DynamicsConfig(),
            State(AttitudeState(IDENTITY, z * rate), orbit),
            _solver(path),
            backend=backend,
            onboard_inputs=OnboardInputs() if enabled else OnboardInputs(on_missing="inhibit"),
            resultsformat=ResultsFormat(obc_mode=True),
        )
        modes = result.satellites["sat_000"].fields["obc_mode"]
        np.testing.assert_array_equal(
            modes[:, 0], [0, expected, expected] if enabled else [0, 0, 0]
        )


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("path", SOLVERS)
def test_strict_gyro_startup_only_waits_for_the_reading(backend: str, path: str) -> None:
    zero = np.zeros(3)
    orbit = OrbitalState.from_cartesian((7e6, 0, 0), (0, 7500.0, 0), 2_461_000.5)
    state = State(AttitudeState(IDENTITY, np.array([0.04, 0.0, 0.0])), orbit)

    def modes(
        guard: Trigger | AngularRateMonitor,
        *,
        enabled: bool = True,
        goal: AngularRateGoal | NadirGoal | None = None,
    ) -> np.ndarray:
        track = ADCSMode(
            "track",
            goal=goal if goal is not None else AngularRateGoal(zero),
            estimator=AttitudeQUEST(),
            sensors={"*": enabled},
        )
        adcs = ADCSSubsystem(
            sensors=[Gyroscope(zero, IDENTITY, IDENTITY, 1.0, 1e-14 * np.eye(3), zero)],
            state_machine=ADCSStateMachine(initial="track", modes=[track]),
        )
        if isinstance(guard, AngularRateMonitor):
            fdir = FDIR([guard], safe_mode="safe")
            transitions = []
        else:
            fdir = None
            transitions = [Transition("wait", "safe", guard)]
        obc = OBCSubsystem(
            state_machine=StateMachine(
                initial="wait",
                modes=[Mode("wait"), Mode("safe")],
                transitions=transitions,
            ),
            fdir=fdir,
        )
        result = simulate(
            Satellite(SatelliteGeometry(4.0, 0.1 * np.eye(3)), adcs=adcs, obc=obc),
            Environment(),
            DynamicsConfig(),
            state,
            _solver(path),
            backend=backend,
            resultsformat=ResultsFormat(obc_mode=True),
        )
        return result.satellites["sat_000"].fields["obc_mode"][:, 0]

    for guard in (AngularRateMonitor(0.02), RateErrorAbove(0.02), ~RateBelow(0.02)):
        np.testing.assert_array_equal(modes(guard), [0, 1, 1])
        with pytest.raises(ValueError, match="angular_rate") as error:
            modes(guard, enabled=False)
        assert "0.25" in str(error.value)

    # A pending reading is unknown through negation. It cannot start a timer.
    np.testing.assert_array_equal(modes(HoldFor(~RateBelow(0.02), 0.25)), [0, 0, 1])
    # Only an unresolved dependency should raise, even in a compound guard.
    altitude = AltitudeAbove(0.0)
    spin = RateAbove(0.02)
    known = MissionTimeAfter(0.0)
    np.testing.assert_array_equal(modes((altitude | known) & spin), [0, 1, 1])
    with pytest.raises(ValueError, match="orbit"):
        modes(altitude & spin)
    with pytest.raises(ValueError, match="orbit"):
        modes(RateErrorAbove(0.02), goal=NadirGoal(constrain_roll=True))
