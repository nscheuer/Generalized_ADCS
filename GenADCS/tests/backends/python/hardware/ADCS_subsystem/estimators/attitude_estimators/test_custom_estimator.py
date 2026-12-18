"""Custom estimates through the public simulator, including closed-loop feedback."""

from pathlib import Path
from threading import Lock

import numpy as np
import pytest

import GenADCS
from GenADCS import (
    ADCSSubsystem,
    AttitudeSolver,
    AttitudeState,
    CoupledDOP853Propagator,
    CoupledRK4Propagator,
    CoupledSolver,
    CustomEstimator,
    DynamicsConfig,
    Environment,
    KeplerianOrbitalPropagator,
    OnboardInputs,
    OrbitalSolver,
    OrbitalState,
    ReactionWheel,
    ResultsFormat,
    RK4AttitudePropagator,
    Satellite,
    SatelliteGeometry,
    SimulationResult,
    Solver,
    State,
    WheelMomentumState,
    simulate,
    simulate_constellation,
)
from GenADCS.backends.python.hardware import (
    ADCSMode,
    ADCSStateMachine,
    AttitudeController,
    QuaternionPD,
)
from GenADCS.backends.python.hardware.ADCS_subsystem.estimator import EstimatorInput
from GenADCS.backends.python.hardware.ADCS_subsystem.sensors import Gyroscope
from GenADCS.backends.python.hardware.OBC_subsystem import (
    EstimatorFailed,
    Mode,
    OBCSubsystem,
    StateMachine,
    Transition,
)

DT = 0.25
Q = np.array([1.0, 0.0, 0.0, 0.0])
ZERO = (0.0, 0.0, 0.0)
BUILDERS = [CustomEstimator, CustomEstimator.from_python]
RK4 = CoupledSolver(CoupledRK4Propagator(DT), tf=1.5, progress=False)


def _run(
    estimator: CustomEstimator | None,
    solver: CoupledSolver | Solver = RK4,
    backend: str = "Python",
    *,
    save_to: Path | None = None,
    machine: ADCSStateMachine | None = None,
    obc: OBCSubsystem | None = None,
    **fields: bool | int,
):
    adcs = ADCSSubsystem(
        N=2,
        sensors=[Gyroscope(np.zeros(3), Q, Q, 1.0, np.eye(3) * 1e-8, np.zeros(3))],
        estimator=estimator,
        state_machine=machine,
        controller=AttitudeController(QuaternionPD(kp=1.0, kd=0.5)),
        reaction_wheels=[ReactionWheel(ZERO, (0.0, 0.0, 1.0), 0.001, 0.1, 1.0)],
    )
    initial = State(
        AttitudeState(Q, ZERO),
        OrbitalState.from_cartesian(
            (6_878_137.0, 0.0, 0.0), (0.0, 7612.6, 0.0), 2461000.5
        ),
        WheelMomentumState(wheel_momentum=np.zeros(1)),
    )
    result = simulate(
        Satellite(SatelliteGeometry(10.0, np.eye(3)), adcs, obc=obc),
        Environment(),
        DynamicsConfig(),
        initial,
        solver,
        backend=backend,
        resultsformat=ResultsFormat(**fields),
        onboard_inputs=OnboardInputs(wheel_momentum="ideal"),
    )
    if save_to is not None:
        result.save(save_to)
    return result.satellites["sat_000"]


def _update(inputs, state, attitude, rate, covariance):
    state[0] += inputs.params[0]
    rate[2] = inputs.readings[inputs.sensor_offsets[0] + 2] + state[0]
    attitude[:] *= 2.0  # The simulator must renormalize every update.
    covariance[0, 0] += inputs.dt
    covariance[5, 5] = 2.0 + inputs.time_s
    inputs.readings[:] = np.nan  # Writes to the snapshot must not corrupt telemetry.


@pytest.mark.parametrize("build", BUILDERS)
@pytest.mark.parametrize(
    "solver",
    [
        RK4,
        CoupledSolver(CoupledDOP853Propagator(DT), tf=1.5, progress=False),
        Solver(
            orbital=OrbitalSolver(KeplerianOrbitalPropagator(DT)),
            attitude=AttitudeSolver(RK4AttitudePropagator(DT)),
            tf=1.5,
            progress=False,
        ),
    ],
    ids=["rk4", "dop853", "split"],
)
def test_updates_precede_feedback_and_reset_on_each_run(build, solver):
    estimator = build(
        _update,
        Q,
        ZERO,
        np.eye(6),
        params=(0.01,),
        state_size=1,
        record=("estimated_rate",),
    )
    for _ in range(2):
        result = _run(
            estimator,
            solver,
            gyroscope_reading=True,
            commanded_wheel_torque=True,
            estimated_attitude=True,
            estimated_covariance=True,
            estimated_attitude_covariance=True,
            estimated_rate_covariance=True,
        )
        expected = result.gyroscope_reading[::2, 2] + 0.01 * np.arange(1, 5)
        assert np.isfinite(expected).all()
        np.testing.assert_allclose(result.estimated_rate[::2, 2], expected)
        assert np.isnan(result.estimated_rate[1::2]).all()
        # With the goal unset, PD feedback damps the latest estimated z rate.
        np.testing.assert_allclose(
            result.commanded_wheel_torque[:, 0], -0.5 * np.repeat(expected, 2)[:7]
        )
        np.testing.assert_allclose(result.estimated_attitude[::2], np.tile(Q, (4, 1)))
        cov = result.estimated_covariance[::2].reshape(4, 6, 6)
        np.testing.assert_allclose(cov[:, 0, 0], [1.0, 1.5, 2.0, 2.5])
        np.testing.assert_allclose(cov[:, 5, 5], [2.0, 2.5, 3.0, 3.5])
        np.testing.assert_allclose(
            result.estimated_attitude_covariance[::2], cov[:, :3, :3].reshape(4, 9)
        )
        np.testing.assert_allclose(
            result.estimated_rate_covariance[::2], cov[:, 3:, 3:].reshape(4, 9)
        )


def test_python_closure_runs_only_on_sensor_ticks_even_with_sparse_results():
    ticks = []
    lock = Lock()  # Local functions and resources need not be serializable.

    def log(inputs, state, attitude, rate, covariance):
        with lock:
            ticks.append((inputs.time_s, inputs.dt))
        assert inputs.sensor_enabled[0]
        np.testing.assert_array_equal(inputs.sensor_orientations[0], Q)

    estimator = CustomEstimator.from_python(log, Q, ZERO, np.eye(6))
    _run(estimator, N=3)
    assert ticks == [(0.0, 0.0), (0.5, 0.5), (1.0, 0.5), (1.5, 0.5)]


def test_callback_errors_reach_the_caller():
    def fail(inputs, state, attitude, rate, covariance):
        if inputs.time_s >= 0.5:
            raise RuntimeError("filter failed")

    with pytest.raises(RuntimeError, match="filter failed"):
        _run(CustomEstimator.from_python(fail, Q, ZERO, np.eye(6)))


def test_constellation_allocates_independent_memory_for_each_spacecraft():
    def counter(inputs, state, attitude, rate, covariance):
        if inputs.readings.size or inputs.sensor_offsets.size:
            raise ValueError("expected an empty measurement snapshot")
        state[0] += 1.0
        rate[2] = state[0]

    estimator = CustomEstimator.from_python(counter, Q, ZERO, np.eye(6), state_size=1)
    satellite = Satellite(
        SatelliteGeometry(10.0, np.eye(3)), ADCSSubsystem(estimator=estimator, N=2)
    )
    state = State(
        AttitudeState(Q, ZERO),
        OrbitalState.from_cartesian(
            (6_878_137.0, 0.0, 0.0), (0.0, 7612.6, 0.0), 2461000.5
        ),
    )
    result = simulate_constellation(
        satellite,
        Environment(),
        DynamicsConfig(),
        [state, state],
        RK4,
        resultsformat=ResultsFormat(estimated_rate=True),
    )
    for run in result.satellites.values():
        np.testing.assert_array_equal(run.estimated_rate[::2, 2], [1, 2, 3, 4])
        assert np.isnan(run.estimated_rate[1::2]).all()


@pytest.mark.parametrize("build", BUILDERS)
def test_saved_estimator_requires_reattachment(build, tmp_path):
    estimator = build(
        _update,
        Q,
        ZERO,
        np.eye(6),
        params=(0.01,),
        state_size=1,
        validate_covariance=False,
        record=("estimated_rate",),
    )
    path = tmp_path / "estimator.h5"
    result = _run(estimator, save_to=path)
    entry = result.satellite_config["estimator"]
    assert entry["requires_reattachment"] is True
    assert "kernel" not in entry["config"]
    saved = SimulationResult.load(path)
    # The kernel is Python code, which the file does not hold: the result says so.
    assert not saved.rerunnable
    with pytest.raises(TypeError, match="CustomEstimator law is Python code"):
        saved.rerun()
    inputs = saved.to_inputs()
    restored = inputs["satellite"].adcs.estimator
    assert isinstance(restored, CustomEstimator)
    for field in ("quaternion", "rate", "covariance", "params"):
        np.testing.assert_array_equal(
            getattr(restored, field), getattr(estimator, field)
        )
    assert restored.state_size == 1
    assert restored.validate_covariance is False
    assert restored.record == estimator.record
    with pytest.raises(ValueError, match="Reattach"):
        simulate(**inputs)
    inputs["satellite"].adcs.estimator = estimator
    replay = simulate(**inputs).satellites["sat_000"]
    # Configurations saved before this option always used strict checks.
    del entry["config"]["validate_covariance"]
    assert result.to_satellite().adcs.estimator.validate_covariance is True
    np.testing.assert_array_equal(replay.estimated_rate, result.estimated_rate)


@pytest.mark.parametrize("build", BUILDERS)
def test_returned_estimates_are_not_silently_ignored(build):
    def returns_rate(inputs, state, attitude, rate, covariance):
        return rate

    with pytest.raises(TypeError, match="return None"):
        _run(build(returns_rate, Q, ZERO, np.eye(6)))


@pytest.mark.parametrize("build", BUILDERS)
@pytest.mark.parametrize("asymmetric", [True, False])
def test_only_posterior_symmetry_and_psd_checks_can_be_disabled(build, asymmetric):
    def update(inputs, state, attitude, rate, covariance):
        if asymmetric:
            covariance[0, 1] = 1e-9
        else:
            # Positive diagonal with eigenvalues 3 and -1 in the first block.
            covariance[0, 1] = covariance[1, 0] = 2.0

    message = "symmetric" if asymmetric else "positive semidefinite"
    with pytest.raises(ValueError, match=message):
        _run(build(update, Q, ZERO, np.eye(6)))

    estimator = build(update, Q, ZERO, np.eye(6), validate_covariance=False)
    result = _run(estimator, estimated_covariance=True)
    rows = result.estimated_covariance[::2].reshape(4, 6, 6)
    np.testing.assert_array_equal(rows[:, 0, 1], 1e-9 if asymmetric else 2.0)
    np.testing.assert_array_equal(rows[:, 1, 0], 0.0 if asymmetric else 2.0)


@pytest.mark.parametrize("build", BUILDERS)
def test_strict_checks_accept_singular_covariance(build):
    def unchanged(inputs, state, attitude, rate, covariance):
        pass

    result = _run(
        build(unchanged, Q, ZERO, np.zeros((6, 6))), estimated_covariance=True
    )
    np.testing.assert_array_equal(result.estimated_covariance[::2], 0.0)


@pytest.mark.parametrize("build", BUILDERS)
@pytest.mark.parametrize("validate_covariance", [True, False])
def test_custom_initial_covariance_is_always_checked(build, validate_covariance):
    initial = np.eye(6)
    initial[0, 1] = 1e-9
    with pytest.raises(ValueError, match="symmetric"):
        build(_update, Q, ZERO, initial, validate_covariance=validate_covariance)
    # A large diagonal can hide asymmetry in correlation units alone.
    scaled = np.eye(6) * 1e8
    scaled[0, 1] = 1e-9
    with pytest.raises(ValueError, match="symmetric"):
        build(_update, Q, ZERO, scaled, validate_covariance=validate_covariance)
    initial[1, 0] = initial[0, 1] = 2.0
    with pytest.raises(ValueError, match="positive semidefinite"):
        build(_update, Q, ZERO, initial, validate_covariance=validate_covariance)


@pytest.mark.parametrize("build", BUILDERS)
def test_covariance_opt_out_requires_a_boolean(build):
    with pytest.raises(TypeError, match="validate_covariance"):
        build(_update, Q, ZERO, np.eye(6), validate_covariance=0)


@pytest.mark.parametrize("build", BUILDERS)
@pytest.mark.parametrize("field", ["quaternion", "rate", "covariance"])
def test_nonfinite_updates_always_fail(build, field):
    def update(inputs, state, attitude, rate, covariance):
        if field == "quaternion":
            attitude[0] = np.nan
        elif field == "rate":
            rate[0] = np.nan
        else:
            covariance[0, 0] = np.nan

    with pytest.raises(ValueError, match=field):
        _run(build(update, Q, ZERO, np.eye(6), validate_covariance=False))


@pytest.mark.parametrize("field", ["quaternion", "rate", "asymmetry", "negative"])
def test_invalid_outputs_are_rejected(field):
    def invalid(inputs, state, attitude, rate, covariance):
        if field == "quaternion":
            attitude[:] = 0.0
        elif field == "rate":
            rate[1] = np.nan
        elif field == "asymmetry":
            covariance[0, 1] = 0.1
        else:
            covariance[0, 0] = -1.0

    with pytest.raises(ValueError, match="quaternion|rate|covariance"):
        _run(CustomEstimator.from_python(invalid, Q, ZERO, np.eye(6)))


@pytest.mark.parametrize(
    "kwargs", [{"params": [np.nan]}, {"params": [[1]]}, {"state_size": -1}]
)
def test_invalid_configuration_is_rejected(kwargs):
    with pytest.raises(ValueError, match="params|state_size"):
        CustomEstimator(_update, Q, ZERO, np.eye(6), **kwargs)


@pytest.mark.parametrize("field", ["measurement_innovation", "kalman_gain"])
def test_missing_filter_diagnostics_are_rejected_before_the_first_tick(field):
    def unexpected(*args):
        pytest.fail("unsupported output request reached the callback")

    with pytest.raises(ValueError, match="diagnostic"):
        _run(
            CustomEstimator.from_python(unexpected, Q, ZERO, np.eye(6)),
            **{field: True},
        )


@pytest.mark.parametrize("backend", ["cpp", "Rust"])
@pytest.mark.parametrize("build", BUILDERS)
def test_native_backends_reject_custom_estimates_at_setup(backend, build):
    with pytest.raises(NotImplementedError, match="CustomEstimator"):
        _run(build(_update, Q, ZERO, np.eye(6)), backend=backend)


@pytest.mark.parametrize("backend", ["Python", "cpp", "Rust"])
def test_custom_estimator_on_mode_is_rejected_before_sampling(backend):
    def unexpected(*args):
        pytest.fail("unexpected callback")

    estimator = CustomEstimator.from_python(unexpected, Q, ZERO, np.eye(6))
    machine = ADCSStateMachine(
        initial="first",
        modes=[ADCSMode("first"), ADCSMode("next", estimator=estimator)],
    )
    with pytest.raises(NotImplementedError, match="CustomEstimator"):
        _run(None, backend=backend, machine=machine)


@pytest.mark.parametrize(
    "solver", [RK4, CoupledSolver(CoupledDOP853Propagator(DT), tf=1.5, progress=False)]
)
def test_estimator_handoff_preserves_clock_and_resets_only_private_memory(solver):
    calls = []

    def update(inputs, state, attitude, rate, covariance):
        calls.append((inputs.time_s, inputs.dt, state[0], rate[2]))
        state[0] += 1.0
        rate[2] += 0.125

    # The built-in filter only predicts. With no torque or gyro update the
    # z rate stays constant, so the callback can check the incoming rate.
    builtin = GenADCS.AttitudeMEKF(Q, ZERO, np.eye(6), 1e-10)
    machine = ADCSStateMachine(
        initial="a",
        modes=[
            ADCSMode("a"),
            ADCSMode("b"),
            ADCSMode("coast", estimator=builtin, sensors={"*": False}),
        ],
        timeline=[(0.5, "b"), (1.0, "coast"), (1.5, "a")],
    )
    estimator = CustomEstimator.from_python(update, Q, ZERO, np.eye(6), state_size=1)
    run = _run(estimator, solver, machine=machine, estimated_rate=True)
    np.testing.assert_allclose(
        calls, [(0, 0, 0, 0), (0.5, 0.5, 1, 0.125), (1.5, 0.5, 0, 0.25)]
    )
    np.testing.assert_allclose(run.estimated_rate[::2, 2], [0.125, 0.25, 0.25, 0.375])


@pytest.mark.parametrize("use_estimated", [False, True])
def test_custom_reference_uses_selected_orbit_and_preserves_telemetry(use_estimated):
    references = []

    def update(inputs, state, attitude, rate, covariance):
        references.append(inputs.references[2].copy())
        inputs.readings[:] = np.nan
        inputs.references[:] = np.nan

    # A known GNSS offset distinguishes the measured orbit from the true one.
    receiver = GenADCS.GNSS(np.eye(6) * 1e-12, np.array([500.0, 0, 0, 0, 0, 0]))
    adcs = ADCSSubsystem(
        sensors=[receiver],
        estimator=CustomEstimator.from_python(update, Q, ZERO, np.eye(6)),
        orbit_estimator=GenADCS.OrbitGNSS(),
    )
    state = State(
        AttitudeState(Q, ZERO),
        OrbitalState.from_cartesian(
            (6_878_137.0, 0.0, 0.0), (0.0, 7612.6, 0.0), 2461000.5
        ),
    )
    run = simulate(
        Satellite(SatelliteGeometry(10.0, np.eye(3)), adcs),
        Environment(),
        DynamicsConfig(),
        state,
        RK4,
        onboard_inputs=OnboardInputs(orbit="estimated" if use_estimated else "ideal"),
        resultsformat=ResultsFormat(
            estimated_position=True, satellite_position=True, gnss_reading=True
        ),
    ).satellites["sat_000"]
    np.testing.assert_array_equal(run.estimated_position, run.gnss_reading[:, :3])
    position = run.satellite_position.copy()
    if use_estimated:
        position[:, 0] += 500.0
    np.testing.assert_allclose(references, -position, rtol=0, atol=1e-5)


def _recovery_obc(hold: int) -> OBCSubsystem:
    machine = StateMachine(
        initial="nominal",
        modes=[Mode("nominal"), Mode("lost")],
        transitions=[Transition("nominal", "lost", EstimatorFailed())],
    )
    return OBCSubsystem(
        state_machine=machine,
        estimator_failure="hold" if hold else "zero",
        estimator_hold_ticks=hold,
    )


@pytest.mark.parametrize("hold", [0, 1])
@pytest.mark.parametrize("field", ["quaternion", "covariance"])
def test_invalid_callback_output_latches_without_truth_feedback(hold: int, field: str) -> None:
    times: list[float] = []

    def update(
        inputs: EstimatorInput,
        state: np.ndarray,
        attitude: np.ndarray,
        rate: np.ndarray,
        covariance: np.ndarray,
    ) -> None:
        times.append(inputs.time_s)
        rate[2] = 0.06
        if inputs.time_s > 0:
            if field == "quaternion":
                attitude[:] = 0.0
            else:
                covariance[0, 0] = np.nan

    result = _run(
        CustomEstimator.from_python(update, Q, np.zeros(3), np.eye(6)),
        obc=_recovery_obc(hold),
        obc_mode=True,
        estimated_attitude=True,
        commanded_wheel_torque=True,
    )
    assert times == [0.0, 0.5]
    np.testing.assert_array_equal(result.fields["obc_mode"][:, 0], [0, 0, 0, 1, 1, 1, 1])
    assert np.isnan(result.fields["estimated_attitude"][2:]).all()
    # Only the estimated z rate is nonzero at startup. Each ADCS interval
    # occupies two output rows and the failing tick starts the first hold.
    expected = np.zeros(7)
    expected[: 2 * (hold + 1)] = -0.03
    np.testing.assert_allclose(result.fields["commanded_wheel_torque"][:, 0], expected)


def test_recovery_does_not_swallow_callback_errors():
    def broken(
        inputs: EstimatorInput,
        state: np.ndarray,
        attitude: np.ndarray,
        rate: np.ndarray,
        covariance: np.ndarray,
    ) -> None:
        raise RuntimeError("filter failed")

    estimator = CustomEstimator.from_python(broken, Q, np.zeros(3), np.eye(6))
    with pytest.raises(RuntimeError, match="filter failed"):
        _run(estimator, obc=_recovery_obc(1))
