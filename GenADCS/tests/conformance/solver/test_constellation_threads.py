"""A fleet gives the same results and errors on one thread and on many.

The Python backend uses threads only with Numba compilation on.
"""

import _thread
import math
import os
import signal
import threading
import time
from types import FrameType
from typing import Any

import numpy as np
import pytest

import GenADCS as g
from GenADCS.backends.python.dynamics import ProjectedAreaDragForceModel
from GenADCS.backends.python.hardware import (
    ADCSMode,
    ADCSStateMachine,
    AttitudeController,
    QuaternionPD,
    ReactionWheel,
)
from GenADCS.backends.python.hardware.ADCS_subsystem.estimator import AttitudeMEKF
from GenADCS.backends.python.hardware.ADCS_subsystem.goals import AngularRateGoal
from GenADCS.backends.python.hardware.ADCS_subsystem.sensors import Gyroscope
from GenADCS.backends.shared import constellation, montecarlo
from GenADCS.backends.shared.constellation import member_threads, one_member_thread

BACKENDS = ("Python", "C", "Rust")
# The Python fleet supports the coupled RK4 integrator only.
CASES = [
    (backend, kind)
    for backend in BACKENDS
    for kind in ("rk4", "dop853", "split")
    if backend != "Python" or kind == "rk4"
]
JD = 2_461_000.5
MU = g.Earth().gravitational_parameter


@pytest.fixture(autouse=True)
def four_processors(monkeypatch: pytest.MonkeyPatch) -> None:
    def four(_pid: int) -> range:
        return range(4)

    monkeypatch.setattr(os, "sched_getaffinity", four, raising=False)


def _satellite(adcs: bool = True) -> g.Satellite:
    # The panel faces +y, the direction of flight.
    panel = g.SatellitePanel((0.0, 0.1, 0.0), (-np.pi / 2, 0.0, 0.0), (1.0, 1.0))
    geometry = g.SatelliteGeometry(mass=4.0, inertia=np.diag([0.08, 0.09, 0.1]), panels=[panel])
    if not adcs:
        return g.Satellite(geometry)
    q, w = np.array([1.0, 0.0, 0.0, 0.0]), np.array([0.0, 0.0, 0.03])
    mode = ADCSMode(
        "track",
        goal=AngularRateGoal(np.zeros(3)),
        controller=AttitudeController(feedback=QuaternionPD(kp=0.1, kd=0.025)),
    )
    sensors: list[Any] = [Gyroscope(np.zeros(3), q, q, 10.0, 4e-6 * np.eye(3), np.zeros(3))]
    subsystem = g.ADCSSubsystem(
        N=2,
        reaction_wheels=[ReactionWheel((0.0, 0.0, 0.0), (0.0, 0.0, 1.0), 0.001, 0.004, 0.01)],
        sensors=sensors,
        estimator=AttitudeMEKF(q, w, np.eye(6) * 1e-5, 0.0),
        state_machine=ADCSStateMachine(initial="track", modes=[mode]),
    )
    return g.Satellite(geometry, adcs=subsystem)


def _state(radius: float, rate: float = 0.03, wheels: int = 1) -> g.State:
    return g.State(
        g.AttitudeState(np.array([1.0, 0.0, 0.0, 0.0]), np.array([0.0, 0.0, rate])),
        g.OrbitalState.from_cartesian([radius, 0.0, 0.0], [0.0, math.sqrt(MU / radius), 0.0], JD),
        g.WheelMomentumState(wheel_momentum=np.zeros(wheels)),
    )


def _solver(kind: str, dt: float, tf: float, progress: bool = False) -> g.Solver | g.CoupledSolver:
    if kind == "split":
        return g.Solver(
            orbital=g.OrbitalSolver(g.KeplerianOrbitalPropagator(dt)),
            attitude=g.AttitudeSolver(g.RK4AttitudePropagator(dt)),
            tf=tf,
            progress=progress,
        )
    propagator = g.CoupledRK4Propagator(dt) if kind == "rk4" else g.CoupledDOP853Propagator(dt=dt)
    return g.CoupledSolver(propagator, tf=tf, progress=progress)


@pytest.mark.parametrize("progress", [False, True])
@pytest.mark.parametrize(("backend", "kind"), CASES)
def test_results_do_not_depend_on_the_thread_count(backend: str, kind: str, progress: bool) -> None:
    satellite = _satellite()
    environment = g.Environment(planetary_body=g.Earth(), atmosphere=g.NRLMSISE00())
    forces: list[object] = (
        [] if kind == "split" else [ProjectedAreaDragForceModel(satellite.geometry)]
    )
    states = [_state(6.8e6 + 2e4 * i, 0.01 * (i + 1)) for i in range(6)]

    def run() -> g.SimulationResult:
        return g.simulate_constellation(
            satellite,  # one object, shared by all members
            environment,
            g.DynamicsConfig(forces=forces, torques=[]),
            states,
            _solver(kind, 0.5, 300.0, progress),
            backend=backend,
            onboard_inputs=g.OnboardInputs(wheel_momentum="ideal"),
            seed=17,
            resultsformat=g.ResultsFormat(
                N=20,
                satellite_position=True,
                satellite_rate=True,
                satellite_wheel_momenta=True,
                aerodynamic_force=True,
                gyroscope_reading=True,
                estimated_rate=True,
                commanded_wheel_torque=True,
            ),
        )

    with one_member_thread():
        alone = run()
    together = run()
    assert list(together.satellites) == list(alone.satellites) == [f"sat_{i:03d}" for i in range(6)]
    for name, expected in alone.satellites.items():
        actual = together.satellites[name]
        assert expected.fields["satellite_position"].shape == (31, 3)
        np.testing.assert_array_equal(actual.times_s, expected.times_s)
        assert actual.fields.keys() == expected.fields.keys()
        for field, values in expected.fields.items():
            np.testing.assert_array_equal(actual.fields[field], values, err_msg=field)


@pytest.mark.parametrize("backend", BACKENDS)
def test_the_reported_failure_does_not_depend_on_the_thread_count(backend: str) -> None:
    # Two members fail in different ways: one falls into the Earth after
    # minutes, the other overflows in the first step.
    falling = g.State(
        g.AttitudeState(np.array([1.0, 0.0, 0.0, 0.0]), np.zeros(3)),
        g.OrbitalState.from_cartesian([6.478e6, 0.0, 0.0], [0.0, 0.0, 0.0], JD),
        g.WheelMomentumState(wheel_momentum=np.zeros(0)),
    )
    states = [_state(7e6, wheels=0), falling, _state(7e6, 1e150, 0), _state(7.1e6, wheels=0)]

    def message() -> str:
        with pytest.raises(ValueError) as error:
            g.simulate_constellation(
                _satellite(adcs=False),
                g.Environment(planetary_body=g.Earth()),
                g.DynamicsConfig(forces=[], torques=[]),
                states,
                _solver("rk4", 1.0, 1000.0),
                backend=backend,
            )
        return str(error.value)

    with one_member_thread():
        expected = message()
    assert {message() for _ in range(5)} == {expected}


@pytest.mark.parametrize(("backend", "kind"), [c for c in CASES if c[1] != "dop853"])
def test_ctrl_c_stops_all_members(backend: str, kind: str) -> None:
    if threading.current_thread() is not threading.main_thread():
        pytest.skip("signal handlers can only be set from the main thread")

    def run(dt: float, tf: float, every: int) -> g.SimulationResult:
        return g.simulate_constellation(
            _satellite(adcs=False),
            g.Environment(planetary_body=g.Earth()),
            g.DynamicsConfig(forces=[], torques=[]),
            [_state(7e6 + i, wheels=0) for i in range(6)],
            _solver(kind, dt, tf),
            backend=backend,
            resultsformat=g.ResultsFormat(N=every),
        )

    run(1.0, 5.0, 1)  # compile first
    armed = [True]

    def raise_interrupt(signum: int, frame: FrameType | None) -> None:
        if armed[0]:
            raise KeyboardInterrupt

    previous = signal.signal(signal.SIGINT, raise_interrupt)
    timer = threading.Timer(1.0, _thread.interrupt_main)
    timer.daemon = True
    try:
        started = time.monotonic()
        timer.start()
        with pytest.raises(KeyboardInterrupt):
            run(0.05, 1.0e6, 10**7)
        armed[0] = False
        assert time.monotonic() - started < 8.0
    finally:
        armed[0] = False
        timer.cancel()
        timer.join()
        signal.signal(signal.SIGINT, previous)
    run(1.0, 5.0, 1)  # the next run is not affected


def test_thread_count_follows_members_and_processors() -> None:
    assert [member_threads(n) for n in (1, 3, 4, 48)] == [1, 3, 4, 4]
    with one_member_thread():
        assert member_threads(48) == 1
    assert member_threads(48) == 4


def test_monte_carlo_workers_do_not_start_member_threads(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen: list[int] = []

    def case(*_: object) -> None:
        seen.append(member_threads(8))

    monkeypatch.setattr(montecarlo, "_exec_mc_case", case)
    montecarlo._exec_mc_worker(())  # pyright: ignore[reportPrivateUsage]
    assert seen == [1]
    assert constellation.member_threads(8) == 4


def test_member_threads_take_no_further_configuration_snapshots(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from GenADCS.backends.shared.simulationresult.configuration import records_configuration, run

    snapshots: list[tuple[object, ...]] = []

    def snapshot(*args: object) -> tuple[None, None]:
        snapshots.append(args)
        return None, None

    monkeypatch.setattr(run, "_snapshot", snapshot)

    @records_configuration()
    def member(index: int) -> tuple[int, int]:
        return index, threading.get_ident()

    @records_configuration(constellation=True)
    def fleet() -> list[Any]:
        return constellation.run_members(member, 4, "C", progress=False)

    results = fleet()
    assert [index for index, _ in results] == [0, 1, 2, 3]
    assert threading.get_ident() not in {thread for _, thread in results}
    assert len(snapshots) == 1


def test_an_interrupt_stops_native_members_without_waiting_for_one_to_finish(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    if threading.current_thread() is not threading.main_thread():
        pytest.skip("interrupts reach the main thread only")
    stop = threading.Event()

    def interrupt(_backend: str, on: bool) -> None:
        if on:
            stop.set()

    monkeypatch.setattr(montecarlo, "_set_native_interrupt", interrupt)
    previous = signal.signal(signal.SIGINT, signal.default_int_handler)
    timer = threading.Timer(0.2, _thread.interrupt_main)
    start = time.perf_counter()
    timer.start()
    try:
        with pytest.raises(KeyboardInterrupt):
            constellation.run_members(lambda _: stop.wait(20.0), 4, "C", progress=False)
    finally:
        timer.cancel()
        signal.signal(signal.SIGINT, previous)
    assert time.perf_counter() - start < 5.0


@pytest.mark.parametrize("backend", ("C", "Rust"))
def test_interrupt_while_submitting_members_stops_existing_work(
    monkeypatch: pytest.MonkeyPatch, backend: str
) -> None:
    """Ctrl-C may arrive while the pool still has more members to submit."""
    from collections.abc import Callable
    from concurrent.futures import Future, ThreadPoolExecutor

    started = threading.Event()
    stop = threading.Event()
    interrupted: list[tuple[str, bool]] = []
    finished: list[tuple[int, bool]] = []
    submit = ThreadPoolExecutor.submit

    def run(index: int) -> None:
        started.set()
        finished.append((index, stop.wait(2.0)))

    def submit_or_interrupt(
        pool: ThreadPoolExecutor, fn: Callable[[int], None], index: int
    ) -> Future[None]:
        if index == 1:
            assert started.wait(2.0)
            raise KeyboardInterrupt
        return submit(pool, fn, index)

    def signal_stop(name: str, on: bool) -> None:
        interrupted.append((name, on))
        if on:
            stop.set()
        else:
            stop.clear()

    monkeypatch.setattr(montecarlo, "_set_native_interrupt", signal_stop)
    monkeypatch.setattr(ThreadPoolExecutor, "submit", submit_or_interrupt)
    with pytest.raises(KeyboardInterrupt):
        constellation.run_members(run, 3, backend, progress=False)
    assert interrupted == [(backend, True), (backend, False)]
    assert finished == [(0, True)]
    assert not stop.is_set()
