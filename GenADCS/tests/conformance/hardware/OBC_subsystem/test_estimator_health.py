"""Estimator acquisition, loss, recovery and command handling on three clocks."""

import numpy as np
import pytest

from GenADCS import (
    DE421,
    IGRF14,
    ADCSSubsystem,
    AttitudeSolver,
    AttitudeState,
    CoupledDOP853Propagator,
    CoupledRK4Propagator,
    CoupledSolver,
    DynamicsConfig,
    Earth,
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
    AttitudeSequentialUKF,
    AttitudeTRIAD,
    AugmentedAttitudeSRUKF,
    AugmentedAttitudeUKF,
)
from GenADCS.backends.python.hardware.ADCS_subsystem.goals import AngularRateGoal, QuaternionGoal
from GenADCS.backends.python.hardware.ADCS_subsystem.sensors import (
    AutonomousStarTracker,
    FineEarthSensor,
    Gyroscope,
    Magnetometer,
)
from GenADCS.backends.python.hardware.OBC_subsystem import (
    After,
    EstimatorFailed,
    EstimatorValid,
    HoldFor,
    Mode,
    RateBelow,
    OBCSubsystem,
    StateMachine,
    Transition,
)

IDENTITY = np.array([1.0, 0.0, 0.0, 0.0])


def _obc(policy: str, backup: str | None = None) -> OBCSubsystem:
    # The two-vector estimator needs both the Earth direction and the field.
    off = {"sensors": {"Magnetometer": False}}
    on = {"sensors": {"Magnetometer": True}}
    recovery = {"adcs": backup, **off} if backup else on
    valid = EstimatorValid() & ~EstimatorFailed()
    acquiring = ~EstimatorValid() & ~EstimatorFailed()
    failed = EstimatorFailed() & ~EstimatorValid()
    machine = StateMachine(
        initial="waiting",
        modes=[
            Mode("waiting", bindings=off),
            Mode("acquire", bindings=on),
            Mode("loss", bindings=off),
            Mode("recover", bindings=recovery),
            Mode("done", bindings=recovery),
        ],
        transitions=[
            Transition("waiting", "acquire", After(2.0) & acquiring),
            Transition("acquire", "loss", valid),
            Transition("loss", "recover", HoldFor(failed, 2.0)),
            Transition("recover", "done", failed if backup == "truth" else valid),
        ],
    )
    if policy == "raise":
        return OBCSubsystem(N=4, state_machine=machine)
    return OBCSubsystem(
        N=4,
        state_machine=machine,
        estimator_failure=policy,
        estimator_hold_ticks=2 if policy == "hold" else 0,
    )


def _solver(path: str) -> CoupledSolver | Solver:
    if path == "split":
        return Solver(
            orbital=OrbitalSolver(KeplerianOrbitalPropagator(dt=0.5)),
            attitude=AttitudeSolver(RK4AttitudePropagator(dt=0.5)),
            tf=11.0,
            progress=False,
        )
    if path == "dop853":
        propagator = CoupledDOP853Propagator(dt=0.5, rtol=1e-11, atol=1e-13)
    else:
        propagator = CoupledRK4Propagator(dt=0.5)
    return CoupledSolver(propagator, tf=11.0, progress=False)


def _run(
    backend: str,
    estimator: AttitudeQUEST | AttitudeTRIAD | None,
    obc: OBCSubsystem,
    path: str = "rk4",
    *,
    rate_only: bool = False,
    inputs: OnboardInputs | None = None,
):
    q = IDENTITY
    zero = np.zeros(3)
    # Require an attitude fix for acquisition tests. With kp=0 the expected
    # torque still follows directly from the rate error about the wheel axis.
    rate = [0.0, 0.0, 0.2]
    goal = AngularRateGoal(rate) if rate_only else QuaternionGoal(q, rate=rate)
    controller = AttitudeController(feedback=QuaternionPD(kp=0.0, kd=0.01))
    adcs = ADCSSubsystem(
        N=2,
        reaction_wheels=[ReactionWheel((0.0, 0.0, 0.0), (0.0, 0.0, 1.0), 0.001, 0.01, 0.5)],
        sensors=[
            FineEarthSensor(zero, q, q, 1e-14 * np.eye(2), np.zeros(2), np.deg2rad([60.0, 60.0])),
            Magnetometer(zero, q, q, 1.0, 1e-22 * np.eye(3), zero),
            Gyroscope(zero, q, q, 1.0, 1e-24 * np.eye(3), zero),
        ],
        state_machine=ADCSStateMachine(
            initial="spin",
            modes=[
                ADCSMode("spin", goal=goal, controller=controller, estimator=estimator),
                ADCSMode(
                    "mekf",
                    goal=goal,
                    controller=controller,
                    estimator=AttitudeMEKF(q, zero, 1e-5 * np.eye(6), 1e-9),
                    reset_estimator=True,
                ),
                ADCSMode("truth", goal=goal, controller=controller),
            ],
        ),
    )
    satellite = Satellite(SatelliteGeometry(4.0, 0.1 * np.eye(3), []), adcs=adcs, obc=obc)
    state = State(
        AttitudeState(q, zero),
        OrbitalState.from_cartesian(
            position=(0.0, 0.0, -7_000_000.0),
            velocity=(7500.0, 0.0, 0.0),
            julian_date=2_461_000.5,
        ),
        WheelMomentumState(wheel_momentum=[0.0]),
    )
    result = simulate(
        satellite,
        Environment(planetary_body=Earth(), magnetic_field=IGRF14()),
        DynamicsConfig(forces=[], torques=[]),
        state,
        _solver(path),
        backend=backend,
        onboard_inputs=inputs
        or (
            OnboardInputs(angular_rate="ideal", wheel_momentum="ideal")
            if estimator is None
            else OnboardInputs(orbit="ideal", wheel_momentum="ideal", on_missing="inhibit")
        ),
        seed=3,
        resultsformat=ResultsFormat(
            N=1,
            obc_mode=True,
            adcs_mode=True,
            commanded_wheel_torque=True,
            satellite_wheel_momenta=True,
            magnetometer_reading=True,
        ),
    )
    return result.satellites["sat_000"]


@pytest.mark.parametrize("backend", ["Python", "C", "Rust"])
@pytest.mark.parametrize("path", ["rk4", "dop853", "split"])
@pytest.mark.parametrize(
    ("estimator", "policy", "backup"),
    [
        (AttitudeQUEST, "raise", None),
        (AttitudeTRIAD, "zero", None),
        (AttitudeQUEST, "hold", None),
        (AttitudeQUEST, "zero", "mekf"),
    ],
)
def test_estimator_health_and_wheel_commands(
    backend: str,
    path: str,
    estimator: type[AttitudeQUEST] | type[AttitudeTRIAD],
    policy: str,
    backup: str | None,
) -> None:
    sat = _run(backend, estimator(), _obc(policy, backup), path)
    t = np.arange(0.0, 11.5, 0.5)
    np.testing.assert_array_equal(sat.times_s, t)

    # OBC runs before the ADCS. First fix at 2 s reaches it at 4 s, then
    # the loss at 4 s reaches it at 6 s. HoldFor expires at 8 s. A fresh
    # fix or the backup filter at 8 s is visible to the OBC at 10 s.
    expected = np.searchsorted([2.0, 4.0, 8.0, 10.0], t, side="right")
    np.testing.assert_array_equal(sat.fields["obc_mode"][:, 0], expected)
    np.testing.assert_array_equal(sat.fields["adcs_mode"][:, 0], (backup is not None) & (t >= 8.0))
    enabled = ((t >= 2.0) & (t < 4.0)) | ((backup is None) & (t >= 8.0))
    field = sat.fields["magnetometer_reading"].reshape(len(t), -1)
    np.testing.assert_array_equal(np.isfinite(field[::2]).all(axis=1), enabled[::2])

    # One second of wheel torque at t=2 changes the rate about the
    # common principal axis by torque / (total inertia - wheel inertia).
    torque = sat.fields["commanded_wheel_torque"][:, 0]
    first = 0.01 * 0.2
    second = 0.01 * (0.2 - first / (0.1 - 0.001))
    cutoff = 6.0 if policy == "hold" else 4.0
    np.testing.assert_array_equal(torque[t < 2.0], 0.0)
    np.testing.assert_allclose(torque[(t >= 2.0) & (t < 3.0)], first, atol=1e-11, rtol=0)
    np.testing.assert_allclose(torque[(t >= 3.0) & (t < cutoff)], second, atol=1e-11, rtol=0)
    np.testing.assert_array_equal(torque[(t >= cutoff) & (t < 8.0)], 0.0)
    assert torque[t == 8.0].item() > 1e-4
    # The wheel records relative momentum. With no external torque, the
    # total angular momentum J*rate + h stays zero through the coast.
    rate = (first + (cutoff - 3.0) * second) / (0.1 - 0.001)
    expected_h = -0.1 * rate
    coast = (t >= cutoff) & (t <= 8.0)
    np.testing.assert_allclose(
        sat.fields["satellite_wheel_momenta"][coast, 0], expected_h, atol=1e-10, rtol=0
    )


@pytest.mark.parametrize("backend", ["Python", "C", "Rust"])
@pytest.mark.parametrize("path", ["rk4", "dop853", "split"])
@pytest.mark.parametrize("policy", ["zero", "hold"])
def test_gyro_supports_rate_only_control_before_first_attitude_fix(
    backend: str, path: str, policy: str
) -> None:
    sat = _run(backend, AttitudeQUEST(), _obc(policy), path, rate_only=True)
    # The first gyro reading is available while QUEST waits for a second vector.
    # Each second of wheel torque reduces rate error by Kd / effective inertia.
    torque = sat.fields["commanded_wheel_torque"][::2, 0]
    expected = 0.002 * (1 - 0.01 / (0.1 - 0.001)) ** np.arange(4)
    np.testing.assert_array_equal(sat.fields["obc_mode"][:4, 0], 0)
    np.testing.assert_allclose(torque[:4], expected, rtol=0, atol=1e-11)
    # A subsequent estimator fault still obeys the configured recovery policy.
    np.testing.assert_allclose(torque[4:6], expected[-1] if policy == "hold" else 0.0, atol=1e-11)
    np.testing.assert_array_equal(torque[6:8], 0.0)
    assert torque[8] > 0.0


@pytest.mark.parametrize("backend", ["Python", "C", "Rust"])
def test_ideal_rate_feedback_does_not_supply_an_estimator_solution(backend: str) -> None:
    machine = StateMachine(
        initial="start",
        modes=[Mode("start"), Mode("run")],
        transitions=[Transition("start", "run", ~EstimatorValid() & ~EstimatorFailed())],
    )
    sat = _run(backend, None, OBCSubsystem(N=4, state_machine=machine), rate_only=True)
    np.testing.assert_array_equal(sat.fields["obc_mode"][:, 0], 1)
    np.testing.assert_allclose(
        sat.fields["commanded_wheel_torque"][0, 0], 0.002, atol=1e-12, rtol=0
    )


@pytest.mark.parametrize("backend", ["Python", "C", "Rust"])
def test_switching_estimator_off_does_not_clear_a_fault(backend: str) -> None:
    sat = _run(backend, AttitudeQUEST(), _obc("zero", "truth"))
    t = sat.times_s
    # Enter estimator-free mode at 8 s. The OBC must still see a fault
    # at 10 s, and the controller must never fall back to truth.
    np.testing.assert_array_equal(sat.fields["adcs_mode"][t >= 8.0, 0], 2)
    np.testing.assert_array_equal(sat.fields["obc_mode"][t >= 10.0, 0], 4)
    np.testing.assert_array_equal(sat.fields["commanded_wheel_torque"][t >= 4.0, 0], 0.0)


@pytest.mark.parametrize(
    ("policy", "ticks", "message"),
    [
        ("ignore", 0, "estimator_failure"),
        ("raise", 1, "estimator_hold_ticks"),
        ("zero", 1, "estimator_hold_ticks"),
        ("hold", 0, "estimator_hold_ticks"),
        ("hold", -1, "estimator_hold_ticks"),
        ("hold", True, "estimator_hold_ticks"),
        ("hold", 1.5, "estimator_hold_ticks"),
        ("hold", 2**31, "estimator_hold_ticks"),
    ],
)
def test_invalid_recovery_settings(policy: str, ticks: int, message: str) -> None:
    machine = StateMachine(initial="run", modes=[Mode("run")], transitions=[])
    with pytest.raises(ValueError, match=message):
        OBCSubsystem(state_machine=machine, estimator_failure=policy, estimator_hold_ticks=ticks)


@pytest.mark.parametrize(("policy", "ticks"), [("zero", 0), ("hold", 2)])
def test_recovery_requires_state_machine(policy: str, ticks: int) -> None:
    with pytest.raises(ValueError, match="state machine"):
        OBCSubsystem(estimator_failure=policy, estimator_hold_ticks=ticks)


@pytest.mark.parametrize("backend", ["Python", "C", "Rust"])
@pytest.mark.filterwarnings(
    "ignore:simulate.*did not record its satellite configuration.*estimator_hold_ticks"
)
def test_revalidate_mutated_policy_at_setup(backend: str) -> None:
    obc = _obc("hold")
    # Normal assignment is blocked by the immutable OBC. Exercise corrupted input.
    with pytest.raises(AttributeError):
        obc.__setattr__("estimator_hold_ticks", 0)
    object.__setattr__(obc, "estimator_hold_ticks", 0)
    with pytest.raises(ValueError, match="estimator_hold_ticks"):
        _run(backend, AttitudeQUEST(), obc)


@pytest.mark.parametrize("backend", ["Python", "C", "Rust"])
@pytest.mark.parametrize("policy", ["raise", "zero", "hold"])
@pytest.mark.parametrize("kind", ["MEKF", "UKF", "augmented UKF"])
def test_unrepresentable_covariance_without_controller(
    backend: str, policy: str, kind: str
) -> None:
    rate = np.zeros(3)
    if kind == "MEKF":
        # dt**2 * P_ww = 1e310 makes the predicted attitude variance overflow.
        covariance = np.zeros((6, 6))
        covariance[5, 5] = 1e306
        adcs = ADCSSubsystem(
            estimator=AttitudeMEKF(IDENTITY, rate, covariance, 0.0, propagation="constant_rate")
        )
    else:
        # A finite PSD overflows on multiplication by dt**3 / 3. With a
        # gyro, the UKF must refactor that prediction before returning.
        augmented = kind == "augmented UKF"
        gyro = Gyroscope(
            rate, IDENTITY, IDENTITY, 1.0, 1e-8 * np.eye(3), rate, estimate_bias=augmented
        )
        filter_type = AugmentedAttitudeUKF if augmented else AttitudeSequentialUKF
        adcs = ADCSSubsystem(
            sensors=[gyro],
            estimator=filter_type(
                IDENTITY,
                rate,
                np.eye(9 if augmented else 6) * 1e-3,
                1e306,
                propagation="constant_rate",
            ),
        )
    machine = StateMachine(
        initial="normal",
        modes=[Mode("normal"), Mode("fault"), Mode("false_recovery")],
        transitions=[
            Transition("normal", "fault", EstimatorFailed()),
            # A failed filter cannot use the true zero rate to leave recovery.
            Transition("fault", "false_recovery", RateBelow(0.1)),
        ],
    )
    obc = OBCSubsystem(
        state_machine=machine,
        estimator_failure=policy,
        estimator_hold_ticks=2 if policy == "hold" else 0,
    )
    satellite = Satellite(SatelliteGeometry(4.0, 0.1 * np.eye(3), []), adcs, obc=obc)
    state = State(
        AttitudeState(IDENTITY, rate),
        OrbitalState.from_cartesian((0.0, 0.0, -7_000_000.0), (7500.0, 0.0, 0.0), 2_461_000.5),
    )

    def run():
        return simulate(
            satellite,
            Environment(planetary_body=Earth(), magnetic_field=IGRF14()),
            DynamicsConfig(forces=[], torques=[]),
            state,
            CoupledSolver(CoupledRK4Propagator(dt=100.0), tf=300.0, progress=False),
            backend=backend,
            onboard_inputs=OnboardInputs(on_missing="inhibit"),
            seed=3,
            resultsformat=ResultsFormat(
                N=1, obc_mode=True, estimated_attitude=True, estimated_covariance=True
            ),
        ).satellites["sat_000"]

    with np.errstate(over="ignore", invalid="ignore"):
        if policy == "raise":
            with pytest.raises(
                ValueError, match=rf"(?i){kind.split()[-1]}.*estimator failure.*tick 1"
            ):
                run()
            return
        result = run()
    # The OBC runs before the failing filter at t=100 s. It can act at 200 s.
    np.testing.assert_array_equal(result.fields["obc_mode"][:, 0], [0, 0, 1, 1])
    np.testing.assert_allclose(result.fields["estimated_attitude"][0], IDENTITY, rtol=0, atol=1e-14)
    assert np.isnan(result.fields["estimated_attitude"][1:]).all()
    assert np.isnan(result.fields["estimated_covariance"][1:]).all()


@pytest.mark.parametrize("backend", ["Python", "C", "Rust"])
@pytest.mark.parametrize("filter_type", [AugmentedAttitudeUKF, AugmentedAttitudeSRUKF])
@pytest.mark.parametrize("policy", ["raise", "zero"])
def test_augmented_failure_between_two_measurements(
    backend: str,
    filter_type: type[AugmentedAttitudeSRUKF] | type[AugmentedAttitudeUKF],
    policy: str,
) -> None:
    # A finite but deliberately extreme prior forces a numerical failure
    # inside the attitude update. The input layout and sensor data are valid.
    zero = np.zeros(3)
    inertia = 0.1 * np.eye(3)
    estimator = filter_type(
        IDENTITY,
        zero,
        1e154 * np.eye(12),
        1e-9,
        estimate_inertia=True,
        initial_inertia=inertia,
    )
    adcs = ADCSSubsystem(
        sensors=[
            Gyroscope(zero, IDENTITY, IDENTITY, 1.0, 1e-8 * np.eye(3), zero),
            AutonomousStarTracker(zero, IDENTITY, IDENTITY, 10.0, 1e-6 * np.eye(3), zero),
        ],
        state_machine=ADCSStateMachine(
            initial="primary",
            modes=[
                ADCSMode("primary", estimator=estimator),
                ADCSMode(
                    "backup",
                    estimator=AttitudeMEKF(IDENTITY, zero, 1e-5 * np.eye(6), 1e-9),
                    reset_estimator=True,
                ),
            ],
        ),
    )
    machine = StateMachine(
        initial="normal",
        modes=[Mode("normal"), Mode("fault", bindings={"adcs": "backup"})],
        transitions=[Transition("normal", "fault", EstimatorFailed())],
    )
    obc = OBCSubsystem(state_machine=machine, estimator_failure=policy)
    state = State(
        AttitudeState(IDENTITY, zero),
        OrbitalState.from_cartesian((0.0, 0.0, -7e6), (7500.0, 0.0, 0.0), 2_461_000.5),
    )

    def run():
        return simulate(
            Satellite(SatelliteGeometry(4.0, inertia, []), adcs, obc=obc),
            Environment(planetary_body=Earth(), ephemeris=DE421(), magnetic_field=IGRF14()),
            DynamicsConfig(forces=[], torques=[]),
            state,
            CoupledSolver(CoupledRK4Propagator(dt=1.0), tf=5.0, progress=False),
            backend=backend,
            seed=3,
            resultsformat=ResultsFormat(N=1, obc_mode=True, adcs_mode=True, estimated_rate=True),
        ).satellites["sat_000"]

    with np.errstate(all="ignore"):
        if policy == "raise":
            with pytest.raises(ValueError, match="estimator failure"):
                run()
            return
        result = run()
    # The next OBC tick can select a fresh backup. No invalid state may
    # be carried into the backup even if numerical limits vary by platform.
    fault = np.flatnonzero(result.fields["obc_mode"][:, 0] == 1)
    assert fault.size and fault[0] > 0
    first = fault[0]
    assert np.isnan(result.fields["estimated_rate"][first - 1]).all()
    np.testing.assert_array_equal(result.fields["adcs_mode"][first:, 0], 1)
    assert np.isfinite(result.fields["estimated_rate"][first:]).all()


@pytest.mark.parametrize("backend", ["Python", "C", "Rust"])
@pytest.mark.parametrize("adaptive", [False, True], ids=["rk4", "dop853"])
@pytest.mark.parametrize("policy", ["raise", "zero", "hold"])
def test_srukf_fault_precedes_wheel_command(backend: str, adaptive: bool, policy: str) -> None:
    """A finite prior can overflow at tick one. Never send that result to a wheel."""
    from GenADCS.backends.python.hardware.ADCS_subsystem import AttitudeSequentialSRUKF

    zero = np.zeros(3)
    # Force a numerical fault, independent of the controller's small initial rate error.
    estimator = AttitudeSequentialSRUKF(
        IDENTITY, np.array([0.002, 0.0, 0.0]), np.eye(6) * 1e154, 1e-12
    )
    hold = ADCSMode(
        "hold",
        goal=QuaternionGoal(IDENTITY),
        estimator=estimator,
        controller=AttitudeController(feedback=QuaternionPD(kp=0.0006, kd=0.008)),
    )
    origin = (0.0, 0.0, 0.0)
    axes = [(1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)]
    adcs = ADCSSubsystem(
        sensors=[
            Gyroscope(zero, IDENTITY, IDENTITY, 2.0, np.eye(3) * 1e-8, zero),
            AutonomousStarTracker(zero, IDENTITY, IDENTITY, 1.0, np.eye(3) * 1e-8, zero, 0.01),
        ],
        reaction_wheels=[ReactionWheel(origin, axis, 1e-5, 0.004, 0.03) for axis in axes],
        state_machine=ADCSStateMachine(initial="hold", modes=[hold]),
    )
    sat = Satellite(SatelliteGeometry(8.0, np.diag([0.13, 0.11, 0.09])), adcs)
    if policy != "raise":
        sat.obc = OBCSubsystem(
            state_machine=StateMachine(initial="run", modes=[Mode("run")], transitions=[]),
            estimator_failure=policy,
            estimator_hold_ticks=int(policy == "hold"),
        )
    state = State(
        AttitudeState(IDENTITY, zero),
        OrbitalState.from_cartesian((0.0, -7e6, 0.0), (7546.0, 0.0, 0.0), 2461000.5),
        WheelMomentumState(wheel_momentum=zero),
    )
    propagator = CoupledDOP853Propagator(1.0) if adaptive else CoupledRK4Propagator(1.0)

    def run():
        return simulate(
            sat,
            Environment(ephemeris=DE421()),
            DynamicsConfig(),
            state,
            CoupledSolver(propagator, tf=1.0 if policy == "raise" else 2.0, progress=False),
            backend=backend,
            onboard_inputs=OnboardInputs(wheel_momentum="ideal"),
            seed=3151,
            resultsformat=ResultsFormat(
                estimated_covariance=True,
                commanded_wheel_torque=True,
                reaction_wheel_torque=True,
                satellite_rate=True,
            ),
        ).satellites["sat_000"]

    with np.errstate(over="ignore", invalid="ignore"):
        if policy == "raise":
            with pytest.raises(ValueError, match=r"(?i)SRUKF.*estimator failure.*tick 1"):
                run()
            return
        result = run()
    assert result.satellite_rate is not None and result.estimated_covariance is not None
    assert np.isfinite(result.satellite_rate).all()
    assert np.isfinite(result.estimated_covariance[0]).all()
    assert np.isnan(result.estimated_covariance[1:]).all()
    for torque in (result.commanded_wheel_torque, result.reaction_wheel_torque):
        assert torque is not None and torque.shape == (3, 3)
        assert np.isfinite(torque).all() and np.any(torque[0] != 0.0)
        np.testing.assert_array_equal(torque[1], torque[0] if policy == "hold" else 0.0)
        np.testing.assert_array_equal(torque[2], 0.0)


@pytest.mark.parametrize("backend", ["Python", "C", "Rust"])
@pytest.mark.parametrize("path", ["rk4", "dop853", "split"])
@pytest.mark.parametrize("policy", ["zero", "hold"])
@pytest.mark.parametrize("estimator", [AttitudeQUEST, AttitudeTRIAD])
@pytest.mark.parametrize("rate_only", [False, True])
def test_unused_determination_loss_preserves_ideal_control(
    backend: str,
    path: str,
    policy: str,
    estimator: type[AttitudeQUEST] | type[AttitudeTRIAD],
    rate_only: bool,
) -> None:
    inputs = OnboardInputs(
        attitude="estimated" if rate_only else "ideal",
        angular_rate="ideal",
        orbit="ideal",
        wheel_momentum="ideal",
    )
    sat = _run(backend, estimator(), _obc(policy), path, rate_only=rate_only, inputs=inputs)
    # The monitor still sees the lost solution and advances to recovery.
    t = sat.times_s
    np.testing.assert_array_equal(
        sat.fields["obc_mode"][:, 0], np.searchsorted([2.0, 4.0, 8.0, 10.0], t, side="right")
    )
    # A one-second command reduces the rate error by kd / (J - Jr).
    # Neither zero nor the last pre-loss torque matches the next command.
    torque = sat.fields["commanded_wheel_torque"][::2, 0]
    expected = 0.002 * (1 - 0.01 / (0.1 - 0.001)) ** np.arange(len(torque))
    np.testing.assert_allclose(torque, expected, rtol=0, atol=1e-11)
