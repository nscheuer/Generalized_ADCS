import inspect
from typing import Any, cast

import numpy as np
import pytest
from numba import types

from GenADCS.backends.python.config import DynamicsConfig
from GenADCS.backends.python.environment import Environment
from GenADCS.backends.python.hardware import ADCSSubsystem, Satellite, SatelliteGeometry
from GenADCS.backends.python.hardware.ADCS_subsystem.sensors import Gyroscope
from GenADCS.backends.python.propagation import CoupledDOP853Propagator
from GenADCS.backends.python.propagation.coupled_propagators.coupled_dop853_propagator import (
    _integrate_adaptive_dynamics,  # pyright: ignore[reportPrivateUsage] -- chunk kernel under test.
)
from GenADCS.backends.python.state import AttitudeState, OrbitalState, State


def test_dop853_embedded_error_and_endpoint_derivative() -> None:
    """Reproduce the native tests' reference value with SciPy's own tableau."""
    from scipy.integrate import DOP853

    from GenADCS.backends.python.propagation.coupled_propagators.coupled_dop853_propagator import (
        _dop853_attempt,
        _prepare,
    )

    mu = 3.986004418e14
    h, rtol = 12.0, 1e-9
    atol = np.full(13, 1e-12)
    y = np.array([1.0, 0, 0, 0, 0, 0, 0.1, 7e6, 0, 0, 0, 7500, 0])

    def rhs(_time: float, state: np.ndarray) -> np.ndarray:
        # Constant spin about z and two-body translation. The quaternion
        # representing the rotation at each stage must have unit norm.
        q = state[:4] / np.linalg.norm(state[:4])
        pos = state[7:10]
        return np.r_[
            0.05 * q[3],
            0.0,
            0.0,
            -0.05 * q[0],
            np.zeros(3),
            state[10:13],
            -mu * pos / np.linalg.norm(pos) ** 3,
        ]

    reference = DOP853(rhs, 0.0, y, h, first_step=h, rtol=rtol, atol=atol)
    reference.step()
    assert reference.t == h
    projected = reference.y.copy()
    projected[:4] /= np.linalg.norm(projected[:4])
    scale = atol + rtol * np.maximum(abs(y), abs(projected))
    # SciPy retains the stage derivatives of the accepted trial in K.
    expected = reference._estimate_error_norm(reference.K, h, scale)
    assert expected == pytest.approx(0.0641769507, abs=1e-8)

    runtime = _prepare(
        Satellite(SatelliteGeometry(10.0, np.eye(3))), Environment(), DynamicsConfig()
    )._replace(mu=mu)
    candidate = np.full_like(y, np.nan)
    stages = np.full((13, y.size), np.nan)
    # Reject a long trial, then retry with the same scratch. The derivative
    # returned by the trial must remain valid when the next trial reuses the slab.
    f = rhs(0.0, y)
    start, slope = y.copy(), f.copy()
    rejected_f, rejected_error = _dop853_attempt(
        y, f, 2451545.0, 2 * h, runtime, rtol, atol, stages, candidate
    )
    assert rejected_error > 1.0
    np.testing.assert_array_equal(y, start)
    np.testing.assert_array_equal(f, slope)
    assert not np.shares_memory(rejected_f, stages)
    assert not np.shares_memory(rejected_f, candidate)
    rejected_slope = rejected_f.copy()
    next_f, error = _dop853_attempt(y, f, 2451545.0, h, runtime, rtol, atol, stages, candidate)
    np.testing.assert_array_equal(rejected_f, rejected_slope)
    np.testing.assert_array_equal(stages[0], slope)
    np.testing.assert_array_equal(stages[12], next_f)
    np.testing.assert_allclose(candidate, projected, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(next_f, rhs(h, projected), rtol=1e-12, atol=1e-12)
    assert error == pytest.approx(expected, abs=1e-8)


def test_dop853_retries_keep_the_initial_row_and_accepted_history() -> None:
    """The first 24 s trial is rejected. Later swaps must preserve saved states."""
    state = State(
        AttitudeState([1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.1]),
        OrbitalState.from_cartesian([7e6, 0.0, 0.0], [0.0, 7500.0, 0.0], 2451545.0),
    )
    satellite = Satellite(SatelliteGeometry(10.0, np.eye(3)))
    times, states = CoupledDOP853Propagator(24.0, rtol=1e-11, atol=1e-14).integrate(
        state, satellite, Environment(), DynamicsConfig(), tf=60.0
    )
    assert times[1] < 24.0
    assert times.size >= 4 and times[-1] == 60.0
    np.testing.assert_array_equal(states[0, :4], [1.0, 0.0, 0.0, 0.0])
    np.testing.assert_allclose(states[:, 0], np.cos(0.05 * times), atol=1e-9, rtol=0.0)
    np.testing.assert_allclose(states[:, 3], -np.sin(0.05 * times), atol=1e-9, rtol=0.0)


def test_dop853_initial_wheel_event_precedes_scratch_swaps(monkeypatch) -> None:
    """An outward-driven wheel starts within the saturation tolerance."""
    from GenADCS import ReactionWheel, WheelMomentumState
    from GenADCS.backends.python.propagation.coupled_propagators import (
        coupled_dop853_propagator as dop,
    )

    prepare = dop._prepare

    def with_command(*args):
        runtime = prepare(*args)
        runtime.wheel_commands[:] = -0.1
        return runtime

    monkeypatch.setattr(dop, "_prepare", with_command)
    wheel = ReactionWheel((0, 0, 0), (0, 0, 1), 1e-3, 1.0, 1.0)
    satellite = Satellite(
        SatelliteGeometry(10.0, np.eye(3)), ADCSSubsystem(reaction_wheels=[wheel])
    )
    h0 = 1.0 - 1e-10
    state = State(
        AttitudeState([1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0]),
        OrbitalState.from_cartesian([7e6, 0.0, 0.0], [0.0, 7500.0, 0.0], 2451545.0),
        WheelMomentumState(wheel_momentum=[h0]),
    )
    _, states = CoupledDOP853Propagator(0.1).integrate(
        state, satellite, Environment(), DynamicsConfig(), tf=0.5, record_every=1
    )
    # Snapping to the limit transfers the difference to the body at t=0.
    np.testing.assert_array_equal(states[:, 13], 1.0)
    np.testing.assert_array_equal(states[:, 6], h0 - 1.0)


def test_coupled_dop853_step_and_integrate_short_horizon() -> None:
    environment = Environment()
    mu = environment.planetary_body.gravitational_parameter
    radius = 7_000_000.0
    state = State(
        AttitudeState(np.array([1.0, 0.0, 0.0, 0.0]), np.array([0.0, 0.0, 0.1])),
        OrbitalState.from_cartesian(
            [radius, 0.0, 0.0], [0.0, np.sqrt(mu / radius), 0.0], 2451545.0
        ),
    )
    satellite = Satellite(SatelliteGeometry(10.0, np.eye(3)))
    propagator = CoupledDOP853Propagator(0.5, rtol=1e-9, atol=1e-12)

    stepped = propagator.step(state, satellite, environment, DynamicsConfig())
    np.testing.assert_allclose(
        stepped.attitude.quaternion_array,
        [np.cos(0.025), 0.0, 0.0, -np.sin(0.025)],
        atol=1e-10,
    )

    times, states = propagator.integrate(state, satellite, environment, DynamicsConfig(), tf=1.0)
    assert times[0] == 0.0
    assert times[-1] == pytest.approx(1.0)
    np.testing.assert_allclose(states[-1, :4], [np.cos(0.05), 0.0, 0.0, -np.sin(0.05)], atol=1e-10)
    assert states[-1, 8] > 0.0
    if hasattr(_integrate_adaptive_dynamics, "nopython_signatures"):
        assert _integrate_adaptive_dynamics.nopython_signatures


@pytest.mark.parametrize("progress", [False, True], ids=["single", "chunked"])
def test_coupled_dop853_stops_and_sensor_ticks_stay_on_the_dt_grid(progress) -> None:
    # 1200 s at dt = 0.1 s is past the ~741 s where an accumulated clock drifts
    # more than 1e-9 * dt off the grid. Stop k must be exactly k * dt.
    environment = Environment()
    mu = environment.planetary_body.gravitational_parameter
    radius = 7_000_000.0
    state = State(
        AttitudeState(np.array([1.0, 0.0, 0.0, 0.0]), np.array([0.0, 0.0, 0.01])),
        OrbitalState.from_cartesian(
            [radius, 0.0, 0.0], [0.0, np.sqrt(mu / radius), 0.0], 2451545.0
        ),
    )
    identity = np.array([1.0, 0.0, 0.0, 0.0])
    gyro = Gyroscope(np.zeros(3), identity, identity, 1.0, 1e-18 * np.eye(3), np.zeros(3))
    satellite = Satellite(SatelliteGeometry(10.0, np.eye(3)), ADCSSubsystem(sensors=[gyro]))
    dt, tf = 0.1, 1200.0

    times, states, clean, _ = cast(Any, CoupledDOP853Propagator(dt))._run(
        state,
        satellite,
        environment,
        DynamicsConfig(),
        tf,
        progress=progress,
        progress_chunk_steps=7,
        record_every=1,
        sensor_every=1,
    )

    steps = np.arange(12_001)
    assert times.size == steps.size
    np.testing.assert_array_equal(times[:-1], steps[:-1] * dt)
    assert times[-1] == tf
    assert np.all(np.isfinite(clean[: steps.size]))
    np.testing.assert_allclose(states[:, 0], np.cos(0.005 * times), atol=1e-7)


def test_coupled_dop853_chunks_carry_the_stop_index(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # progress=True integrates in chunks of accepted steps. Past 2^20 stops,
    # t / dt can round to the float below the stop index k, more than 1e-10
    # under it; at dt = 0.1 s, k = 1,312,869 (131,286.9 s) is such a stop.
    # Restarting the index from t at a chunk start on stop k then repeated the
    # stop with a zero step ("step is too small to advance simulation time").
    # A run from t = 0 needs 1.3e6 steps to get there, so the first chunk is
    # moved to start on stop k - 1; the chunk loop itself runs unchanged. With
    # 1-step chunks the second chunk starts on stop k. Stop j must be exactly
    # j * dt, and the torque-free spin turns by w * dt per stop.
    environment = Environment()
    mu = environment.planetary_body.gravitational_parameter
    radius = 7_000_000.0
    state = State(
        AttitudeState(np.array([1.0, 0.0, 0.0, 0.0]), np.array([0.0, 0.0, 0.01])),
        OrbitalState.from_cartesian(
            [radius, 0.0, 0.0], [0.0, np.sqrt(mu / radius), 0.0], 2451545.0
        ),
    )
    satellite = Satellite(SatelliteGeometry(10.0, np.eye(3)))
    dt, k = 0.1, 1_312_869
    names = list(
        inspect.signature(
            getattr(
                _integrate_adaptive_dynamics,
                "py_func",
                _integrate_adaptive_dynamics,
            )
        ).parameters
    )
    t_arg, steps_arg = names.index("t"), names.index("max_accepted_steps")

    def start_first_chunk_on_stop_before_k(*args: Any) -> Any:
        if args[steps_arg] > 0 and args[t_arg] == 0.0:
            args = (*args[:t_arg], (k - 1) * dt, *args[t_arg + 1 :])
        return _integrate_adaptive_dynamics(*args)

    monkeypatch.setattr(
        "GenADCS.backends.python.propagation.coupled_propagators"
        ".coupled_dop853_propagator._integrate_adaptive_dynamics",
        start_first_chunk_on_stop_before_k,
    )
    times, states = CoupledDOP853Propagator(dt).integrate(
        state,
        satellite,
        environment,
        DynamicsConfig(),
        (k + 3) * dt,
        progress=True,
        progress_chunk_steps=1,
        record_every=1,
    )

    stops = np.arange(k, k + 4)
    np.testing.assert_array_equal(times, np.append(0.0, stops * dt))
    np.testing.assert_allclose(
        states[1:, 0], np.cos(0.005 * dt * (stops - (k - 1))), rtol=0.0, atol=1e-10
    )


@pytest.mark.parametrize("progress", [False, True], ids=["single", "chunked"])
def test_dop853_trial_limit_counts_rejections_across_chunks(monkeypatch, progress) -> None:
    from GenADCS.backends.python.propagation.coupled_propagators import (
        coupled_dop853_propagator as dop853,
    )

    # The same public budget applies regardless of recording or progress.
    assert dop853.MAX_DOP853_TRIALS == 2_147_483_647
    # Use the SciPy reference spin with both tolerances 100 times smaller.
    # The first trial has error ~6.42. One rejection and two accepted steps
    # require three trials, even with a progress update after each acceptance.
    state = State(
        AttitudeState(np.array([1.0, 0.0, 0.0, 0.0]), np.array([0.0, 0.0, 0.1])),
        OrbitalState.from_cartesian([7e6, 0, 0], [0, 7500, 0], 2451545.0),
    )
    satellite = Satellite(SatelliteGeometry(10.0, np.eye(3)))
    propagator = CoupledDOP853Propagator(12.0, rtol=1e-11, atol=1e-14)

    def run(tf=12.0, record_every=None):
        return propagator.integrate(
            state,
            satellite,
            Environment(),
            DynamicsConfig(),
            tf=tf,
            progress=progress,
            progress_chunk_steps=1,
            record_every=record_every,
        )

    monkeypatch.setattr(dop853, "MAX_DOP853_TRIALS", 2)
    with pytest.raises(ValueError, match="^DOP853 exceeded maximum trials$"):
        run()
    monkeypatch.setattr(dop853, "MAX_DOP853_TRIALS", 3)
    for _ in range(2):
        times, _ = run()
        assert len(times) == 3
        assert times[-1] == 12.0
    # Recording at 12 s cannot reset the remaining trial budget.
    with pytest.raises(ValueError, match="^DOP853 exceeded maximum trials$"):
        run(tf=24.0, record_every=1)


def test_coupled_dop853_progress_compiles_the_kernel_once() -> None:
    # Numba compiles the kernel once per set of argument types, and an argument
    # left to its default has a type of its own. The warm-up, chunk and
    # single-shot calls must pass every argument, or a cold progress=True run
    # compiles the kernel a second time under the progress bar.
    environment = Environment()
    mu = environment.planetary_body.gravitational_parameter
    radius = 7_000_000.0
    state = State(
        AttitudeState(np.array([1.0, 0.0, 0.0, 0.0]), np.array([0.0, 0.0, 0.1])),
        OrbitalState.from_cartesian(
            [radius, 0.0, 0.0], [0.0, np.sqrt(mu / radius), 0.0], 2451545.0
        ),
    )
    satellite = Satellite(SatelliteGeometry(10.0, np.eye(3)))
    propagator = CoupledDOP853Propagator(0.5)

    for progress in (True, False):
        propagator.integrate(
            state, satellite, environment, DynamicsConfig(), 1.0, progress=progress
        )

    for signature in getattr(_integrate_adaptive_dynamics, "signatures", ()):
        assert not any(isinstance(arg, types.Omitted) for arg in signature)


@pytest.mark.parametrize(
    ("dt", "divisor", "record_every"),
    [(0.1, 1, 1), (0.1, 2, 1), (0.1, 3, 1), (0.3, 1, 1), (0.2, 1, 1), (0.1, 1, 7)],
    ids=["dt0.1", "dt0.1-half", "dt0.1-third", "dt0.3", "dt0.2", "dt0.1-every7"],
)
def test_coupled_dop853_lands_on_stops_when_max_step_divides_dt(
    dt: float, divisor: int, record_every: int
) -> None:
    # max_step = dt / divisor ends steps within round-off of a stop without the
    # step being cut to it. Such a step must count as the stop and land on it
    # (0ca93805 does this with a 1e-10 relative window); otherwise the next
    # step is zero or below min_step, or the stop is never recorded. Stops are
    # k * record_every * dt, then tf: exactly for record_every = 1, otherwise
    # up to the rounding of that product.
    environment = Environment()
    mu = environment.planetary_body.gravitational_parameter
    radius = 7_000_000.0
    state = State(
        AttitudeState(np.array([1.0, 0.0, 0.0, 0.0]), np.array([0.0, 0.0, 0.01])),
        OrbitalState.from_cartesian(
            [radius, 0.0, 0.0], [0.0, np.sqrt(mu / radius), 0.0], 2451545.0
        ),
    )
    satellite = Satellite(SatelliteGeometry(10.0, np.eye(3)))
    tf = 1200.0

    times, states = CoupledDOP853Propagator(dt, max_step=dt / divisor).integrate(
        state, satellite, environment, DynamicsConfig(), tf, record_every=record_every
    )

    full = round(tf / dt)
    stops = np.arange(0, full + 1, record_every)
    expected = np.append(stops * dt, tf) if full % record_every else stops * dt
    assert times.size == expected.size
    rtol = 0.0 if record_every == 1 else 1e-15
    np.testing.assert_allclose(times[:-1], expected[:-1], rtol=rtol, atol=0.0)
    assert times[-1] == tf
    np.testing.assert_allclose(states[:, 0], np.cos(0.005 * times), atol=1e-7)


def test_coupled_dop853_validates_parameters() -> None:
    with pytest.raises(ValueError, match="dt must be finite and positive"):
        CoupledDOP853Propagator(0.0)
    with pytest.raises(ValueError, match="rtol must be finite and positive"):
        CoupledDOP853Propagator(0.5, rtol=0.0)
    with pytest.raises(ValueError, match="atol"):
        CoupledDOP853Propagator(0.5, atol=np.ones(5))
    with pytest.raises(ValueError, match="min_step"):
        CoupledDOP853Propagator(0.5, max_step=0.1, min_step=0.2)


def test_coupled_dop853_updates_augmented_estimator() -> None:
    from GenADCS.backends.python.hardware import ADCSSubsystem
    from GenADCS.backends.python.hardware.ADCS_subsystem.estimator import (
        AugmentedAttitudeMEKF,
    )
    from GenADCS.backends.python.hardware.ADCS_subsystem.sensors import Gyroscope
    from GenADCS.backends.python.simulate import ResultsFormat, simulate
    from GenADCS.backends.python.solver import CoupledSolver

    identity = np.array([1.0, 0.0, 0.0, 0.0])
    gyro = Gyroscope(
        np.zeros(3),
        identity,
        identity,
        10.0,
        np.eye(3) * 1e-8,
        np.array([0.05, -0.03, 0.02]),
        estimate_bias=True,
    )
    estimator = AugmentedAttitudeMEKF(
        identity,
        np.array([0.2, 0.2, 0.2]),
        np.eye(9) * 0.1,
        1e-8,
    )
    satellite = Satellite(
        SatelliteGeometry(10.0, np.eye(3)),
        ADCSSubsystem(sensors=[gyro], estimator=estimator, N=1),
    )
    state = State(
        AttitudeState(identity, np.array([0.0, 0.0, 0.1])),
        OrbitalState.from_cartesian([7e6, 0.0, 0.0], [0.0, 7500.0, 0.0], 2451545.0),
    )
    result = simulate(
        satellite,
        Environment(),
        DynamicsConfig(),
        state,
        CoupledSolver(CoupledDOP853Propagator(0.5), tf=1.0),
        resultsformat=ResultsFormat(
            estimated_attitude=True,
            estimated_rate=True,
            estimated_sensor_biases=True,
        ),
        seed=7,
    )
    fields = result.satellites["sat_000"].fields
    assert np.isfinite(fields["estimated_attitude"]).all()
    assert np.isfinite(fields["estimated_rate"]).all()
    assert np.isfinite(fields["estimated_sensor_biases"]).all()
    assert not np.allclose(fields["estimated_rate"][-1], [0.2, 0.2, 0.2])
    assert not np.allclose(fields["estimated_sensor_biases"][-1], [0.0, 0.0, 0.0])
