"""Integration guards: refuse a broken run, keep the epoch moving, stay interruptible.

Every expected value is a definition or a closed form, not a backend output:

* A position closer to the centre than the body radius is inside the body.
* A body released from rest at height h above a sphere of radius R falls
  radially; with g = mu / (R + h)^2 at the start and a growing pull afterwards,
  it reaches the surface in less than sqrt(2 h / g) seconds, so a run of
  several times that time must have crossed the surface.
* A run that overflows to NaN or infinity has no state worth returning.
* A DOP853 run of tf seconds with a row every N steps of dt has
  tf / (N dt) + 1 rows, however many trial steps it took.
* ``step()`` freezes the orbit but moves its epoch by dt / 86400 days.
* A pending SIGINT (what Ctrl-C leaves behind) raises KeyboardInterrupt long
  before a long run would end.
"""

import _thread
import math
import signal
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest

from GenADCS import (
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
    OrbitalState,
    ResultsFormat,
    RK4AttitudePropagator,
    Satellite,
    SatelliteGeometry,
    Solver,
    State,
    simulate,
    simulate_constellation,
)

# Some runs here end between recorded rows. The tf-grid warning itself is
# tested in tests/conformance/propagation/test_tf_record_grid_warning.py.
pytestmark = pytest.mark.filterwarnings("ignore:Solver tf = .* recording interval:UserWarning")

BACKENDS = ("Python", "C", "Rust")
JD = 2_461_000.5
EARTH_RADIUS_M = 6_378_137.0


def _satellite() -> Satellite:
    return Satellite(
        geometry=SatelliteGeometry(
            mass=6.0, inertia=np.diag((0.13, 0.10, 0.05)), panels=[]
        )
    )


def _state(position, velocity, rates=(0.0, 0.0, 0.01)) -> State:
    return State(
        attitude=AttitudeState(orientation=(1.0, 0.0, 0.0, 0.0), rates=rates),
        orbit=OrbitalState.from_cartesian(position, velocity, julian_date=JD),
    )


def _solver(kind: str, dt: float, tf: float):
    if kind == "rk4":
        return CoupledSolver(CoupledRK4Propagator(dt), tf=tf, progress=False)
    if kind == "dop853":
        return CoupledSolver(CoupledDOP853Propagator(dt=dt), tf=tf, progress=False)
    return Solver(
        orbital=OrbitalSolver(KeplerianOrbitalPropagator(dt)),
        attitude=AttitudeSolver(RK4AttitudePropagator(dt)),
        tf=tf,
        progress=False,
    )


def _run(backend, state, solver, **results):
    return simulate(
        _satellite(),
        Environment(planetary_body=Earth()),
        DynamicsConfig(forces=[], torques=[]),
        state,
        solver,
        backend=backend,
        resultsformat=ResultsFormat(**results),
    )


@pytest.mark.parametrize("kind", ["rk4", "dop853", "split"])
@pytest.mark.parametrize("backend", BACKENDS)
def test_orbit_inside_the_body_is_refused_before_integrating(backend, kind):
    radius = 3.0e6  # less than half the Earth radius
    speed = math.sqrt(Earth().gravitational_parameter / radius)
    with pytest.raises(ValueError, match="inside the central body"):
        _run(backend, _state((radius, 0.0, 0.0), (0.0, speed, 0.0)), _solver(kind, 1.0, 10.0))


@pytest.mark.parametrize("tf", [0.0, 1.0])
@pytest.mark.parametrize("backend", BACKENDS)
def test_constellation_checks_every_initial_state(backend, tf):
    # The second member starts 1 m underground but is already outside
    # after one step. Checking only accepted steps misses both runs.
    valid = _state((7e6, 0.0, 0.0), (0.0, 7500.0, 0.0))
    buried = _state((EARTH_RADIUS_M - 1.0, 0.0, 0.0), (100.0, 7500.0, 0.0))
    with pytest.raises(ValueError, match="inside the central body"):
        simulate_constellation(
            _satellite(),
            Environment(planetary_body=Earth()),
            DynamicsConfig(forces=[], torques=[]),
            [valid, buried],
            _solver("rk4", 1.0, tf),
            backend=backend,
            resultsformat=ResultsFormat(N=10),
        )


@pytest.mark.parametrize("kind", ["rk4", "dop853"])
@pytest.mark.parametrize("backend", BACKENDS)
def test_fall_through_the_surface_is_refused(backend, kind):
    height = 100e3
    start = EARTH_RADIUS_M + height
    g = Earth().gravitational_parameter / start**2
    fall_time = math.sqrt(2.0 * height / g)  # upper bound on the time to the surface
    assert fall_time < 200.0
    with pytest.raises(ValueError, match="inside the central body"):
        _run(backend, _state((start, 0.0, 0.0), (0.0, 0.0, 0.0)), _solver(kind, 1.0, 4.0 * fall_time))


@pytest.mark.parametrize("kind", ["rk4", "split"])
@pytest.mark.parametrize("backend", BACKENDS)
def test_overflowing_state_is_refused_not_returned(backend, kind):
    radius = 7.0e6
    speed = math.sqrt(Earth().gravitational_parameter / radius)
    state = _state((radius, 0.0, 0.0), (0.0, speed, 0.0), rates=(1e150, 1e150, 1e150))
    with pytest.raises(ValueError, match="non-finite state"):
        _run(backend, state, _solver(kind, 1.0, 10.0))


@pytest.mark.parametrize("backend", BACKENDS)
def test_dop853_sparse_output_over_ten_million_base_ticks(backend: str) -> None:
    # This is the long output grid from the integration guard regression.
    # The previous solver could grow to a 10 s output interval. Keep that
    # physical cap explicit instead of forcing 10 million interpreted steps.
    dt, every, tf = 0.01, 1000, 100_100.0
    radius = 7.0e6
    speed = math.sqrt(Earth().gravitational_parameter / radius)
    result = _run(
        backend,
        _state((radius, 0.0, 0.0), (0.0, speed, 0.0)),
        CoupledSolver(CoupledDOP853Propagator(dt, max_step=10.0), tf=tf, progress=False),
        N=every,
    )
    times = np.asarray(result.satellites["sat_000"].times_s, dtype=float)
    expected = np.arange(0, round(tf / dt) + 1, every) * dt
    np.testing.assert_array_equal(times, expected)


def test_attitude_step_moves_the_epoch_and_freezes_the_orbit(
    propagation_backend: SimpleNamespace,
) -> None:
    propagation = propagation_backend.propagation
    if propagation_backend.name == "rust":
        pytest.skip("the Rust RK4 attitude propagator is a configuration marker without step()")
    stepper = propagation.RK4AttitudePropagator(1.0)
    state_module = propagation_backend.state
    config = propagation_backend.config
    hardware = propagation_backend.hardware
    environment = propagation_backend.environment
    position, velocity = (7.0e6, 0.0, 0.0), (0.0, 7500.0, 0.0)
    state = state_module.State(
        state_module.AttitudeState((1.0, 0.0, 0.0, 0.0), (0.0, 0.0, 0.01)),
        state_module.OrbitalState.from_cartesian(position, velocity, JD),
    )
    satellite = hardware.Satellite(
        hardware.SatelliteGeometry(mass=6.0, inertia=np.diag((0.13, 0.10, 0.05)), panels=[])
    )
    steps = 1800
    for _ in range(steps):
        state = stepper.step(
            state, satellite, environment.Environment(), config.DynamicsConfig(forces=[], torques=[])
        )
    assert state.orbit.julian_date == JD + steps / 86400.0
    np.testing.assert_array_equal(state.orbit.position, position)
    np.testing.assert_array_equal(state.orbit.velocity, velocity)


def _interrupt_after(delay_s: float) -> threading.Timer:
    # interrupt_main() marks SIGINT as pending for the main thread, as Ctrl-C
    # does, without sending the process a signal: os.kill(pid, SIGINT) ends the
    # process on Windows and would take the test worker with it.
    timer = threading.Timer(delay_s, _thread.interrupt_main)
    timer.daemon = True
    return timer


@pytest.mark.parametrize("kind", ["rk4", "split"])
@pytest.mark.parametrize("backend", BACKENDS)
def test_ctrl_c_interrupts_a_long_run_promptly(backend, kind):
    if threading.current_thread() is not threading.main_thread():
        pytest.skip("signal handlers can only be set from the main thread")
    radius = 7.0e6
    speed = math.sqrt(Earth().gravitational_parameter / radius)
    state = _state((radius, 0.0, 0.0), (0.0, speed, 0.0))
    # Warm up compiled kernels so the signal lands inside the long run.
    _run(backend, state, _solver(kind, 1.0, 5.0))

    # The handler only raises inside the long run, so a late interrupt cannot
    # reach pytest itself.
    armed = [True]

    def raise_interrupt(signum, frame):
        if armed[0]:
            raise KeyboardInterrupt

    previous = signal.signal(signal.SIGINT, raise_interrupt)
    try:
        timer = _interrupt_after(1.0)
        started = time.monotonic()
        timer.start()
        # A million seconds at dt = 0.05 is 2e7 steps: tens of seconds on any backend.
        with pytest.raises(KeyboardInterrupt):
            _run(backend, state, _solver(kind, 0.05, 1.0e6), N=10**7)
        armed[0] = False
        assert time.monotonic() - started < 8.0
    finally:
        armed[0] = False
        timer.cancel()
        timer.join()
        signal.signal(signal.SIGINT, previous)
