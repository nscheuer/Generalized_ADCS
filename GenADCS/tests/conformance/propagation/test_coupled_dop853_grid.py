"""CoupledDOP853 keeps every backend's clock, rows and ticks on the dt grid.

The expected values come from the definition of the grid, not from any backend:
row k of a run with step dt is at k * dt, a run of tf seconds has tf / dt + 1
rows, an ADCS with N = n senses on every n-th step, and an OBC timeline event
at time T fires on the first OBC tick at or after T. A torque-free spin about a
principal axis has the analytic attitude q0(t) = cos(w t / 2).

TF is past 741 s, where the old accumulated DOP853 clock left the grid at
dt = 0.1 s and rows and ticks started to disappear. A max_step that divides dt
ends steps within round-off of a stop; those steps must still land on it.
"""

import math
from types import SimpleNamespace

import numpy as np
import pytest

from GenADCS import (
    ADCSSubsystem,
    AttitudeState,
    CoupledDOP853Propagator,
    CoupledSolver,
    DynamicsConfig,
    Earth,
    Environment,
    OrbitalState,
    ResultsFormat,
    Satellite,
    SatelliteGeometry,
    State,
    simulate,
)
from GenADCS.backends.python.hardware import (
    Mode,
    OBCStateMachine,
    OBCSubsystem,
    Telecommand,
    Transition,
)
from GenADCS.backends.python.hardware.ADCS_subsystem.sensors import Gyroscope

BACKENDS = ("Python", "C", "Rust")
TF = 1200.0
RATE = 0.01  # rad/s about the z principal axis


def _environment_and_state():
    earth = Earth()
    radius = 6_878_137.0
    speed = math.sqrt(earth.gravitational_parameter / radius)
    state = State(
        attitude=AttitudeState(orientation=(1.0, 0.0, 0.0, 0.0), rates=(0.0, 0.0, RATE)),
        orbit=OrbitalState.from_cartesian(
            (radius, 0.0, 0.0), (0.0, speed, 0.0), julian_date=2_461_000.5
        ),
    )
    return Environment(planetary_body=earth), state


def _geometry():
    return SatelliteGeometry(mass=6.0, inertia=np.diag((0.13, 0.10, 0.05)), panels=[])


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("stride", [1, 10])
def test_capped_passive_orbit_matches_circular_solution(backend: str, stride: int) -> None:
    """A coarse output grid must still respect the requested integration cap."""
    radius = 7.0e6
    earth = Earth()
    mean_motion = math.sqrt(earth.gravitational_parameter / radius**3)
    state = State(
        AttitudeState(np.array([1.0, 0.0, 0.0, 0.0]), np.zeros(3)),
        OrbitalState.from_cartesian(
            (radius, 0.0, 0.0), (0.0, radius * mean_motion, 0.0), 2_461_000.5
        ),
    )
    result = simulate(
        Satellite(_geometry(), ADCSSubsystem()),
        Environment(planetary_body=earth),
        DynamicsConfig(forces=[], torques=[]),
        state,
        CoupledSolver(CoupledDOP853Propagator(dt=60.0, max_step=60.0), tf=6000.0, progress=False),
        backend=backend,
        resultsformat=ResultsFormat(N=stride, satellite_position=True),
    ).satellites["sat_000"]
    times = np.arange(0.0, 6001.0, 60.0 * stride)
    phase = mean_motion * times
    exact = radius * np.column_stack((np.cos(phase), np.sin(phase), np.zeros_like(phase)))
    np.testing.assert_array_equal(result.times_s, times)
    assert result.satellite_position is not None
    np.testing.assert_allclose(result.satellite_position, exact, rtol=0.0, atol=1e-5)


def _gyroscope():
    identity = np.array([1.0, 0.0, 0.0, 0.0])
    return Gyroscope(
        position=np.zeros(3),
        orientation=identity,
        misalignment=identity,
        saturation_value=1.0,
        noise=1e-18 * np.eye(3),
        bias=np.zeros(3),
    )


def _run(backend, satellite, dt, out_n, max_step=np.inf, **fields):
    environment, state = _environment_and_state()
    solver = CoupledSolver(
        CoupledDOP853Propagator(dt=dt, max_step=max_step), tf=TF, progress=False
    )
    result = simulate(
        satellite,
        environment,
        DynamicsConfig(forces=[], torques=[]),
        state,
        solver,
        backend=backend,
        resultsformat=ResultsFormat(N=out_n, **fields),
    )
    return result.satellites["sat_000"]


@pytest.mark.parametrize(
    ("dt", "adcs_n", "out_n", "max_step"),
    [
        (0.1, 1, 1, np.inf),
        (0.3, 1, 1, np.inf),
        (0.25, 1, 1, np.inf),
        (0.1, 3, 4, np.inf),
        # max_step = dt: 0.2 + 0.1 rounds onto the stop 3 * 0.1, and at dt = 0.2
        # the last step rounds onto tf.
        (0.1, 1, 1, 0.1),
        (0.3, 1, 1, 0.3),
        (0.2, 1, 1, 0.2),
    ],
    ids=[
        "dt0.1",
        "dt0.3",
        "dt0.25",
        "dt0.1-adcs3-out4",
        "dt0.1-max_step-dt",
        "dt0.3-max_step-dt",
        "dt0.2-max_step-dt",
    ],
)
@pytest.mark.parametrize("backend", BACKENDS)
def test_dop853_rows_and_sensing_ticks_stay_on_the_dt_grid(
    backend, dt, adcs_n, out_n, max_step
):
    satellite = Satellite(
        geometry=_geometry(), adcs=ADCSSubsystem(sensors=[_gyroscope()], N=adcs_n)
    )
    result = _run(backend, satellite, dt, out_n, max_step, gyroscope_clean=True)

    steps = np.arange(0, round(TF / dt) + 1, out_n)
    times = np.asarray(result.times_s, dtype=float)
    assert times.size == steps.size
    np.testing.assert_array_equal(times[:-1], steps[:-1] * dt)
    assert times[-1] == TF

    # Every row on an ADCS tick carries a fresh sample; rows between ticks do not.
    gyro = np.asarray(result.gyroscope_clean, dtype=float)
    sensed = np.all(np.isfinite(gyro), axis=1)
    np.testing.assert_array_equal(sensed, steps % adcs_n == 0)
    np.testing.assert_allclose(gyro[sensed], np.tile([0.0, 0.0, RATE], (sensed.sum(), 1)), atol=1e-12)

    q = np.asarray(result.satellite_attitude, dtype=float)
    np.testing.assert_allclose(q[:, 0], np.cos(0.5 * RATE * times), atol=1e-7)


@pytest.mark.parametrize("backend", BACKENDS)
def test_dop853_obc_timeline_event_fires_on_its_tick(backend):
    dt = 0.1
    machine = OBCStateMachine(
        modes=[Mode("WAIT"), Mode("GO")],
        initial="WAIT",
        transitions=[Transition(source="WAIT", target="GO", trigger=Telecommand("GO"))],
        timeline=[(900.05, "GO")],
    )
    satellite = Satellite(
        geometry=_geometry(),
        adcs=ADCSSubsystem(),
        obc=OBCSubsystem(state_machine=machine, N=1),
    )
    result = _run(backend, satellite, dt, 1, obc_mode=True)

    rows = round(TF / dt) + 1
    mode = np.asarray(result.obc_mode, dtype=float)[:, 0]
    assert mode.size == rows
    # 900.05 s lies between steps 9000 and 9001, so the command fires at step 9001.
    expected = np.where(np.arange(rows) >= 9001, 1.0, 0.0)
    np.testing.assert_array_equal(mode, expected)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("max_step", [None, 60.0, np.inf])
def test_dense_output_preserves_circular_orbit_and_spin(
    backend: str, max_step: float | None
) -> None:
    # An independent circular orbit and a principal-axis spin check interior
    # values. Bitwise comparisons separately catch any effect on propagation.
    env, state = _environment_and_state()
    dt = 2.0

    def run(n: int):
        settings: dict[str, float] = {} if max_step is None else {"max_step": max_step}
        prop = CoupledDOP853Propagator(dt, rtol=1e-11, atol=1e-14, **settings)
        if max_step is None:
            assert prop.max_step == dt
        return simulate(
            Satellite(_geometry(), ADCSSubsystem()),
            env,
            DynamicsConfig(forces=[], torques=[]),
            state,
            CoupledSolver(prop, tf=1200.0, progress=False),
            backend=backend,
            resultsformat=ResultsFormat(N=n, satellite_position=True, satellite_attitude=True),
        ).satellites["sat_000"]

    full = run(1)
    sparse = run(15)
    np.testing.assert_array_equal(full.times_s, np.arange(601) * dt)
    np.testing.assert_array_equal(sparse.times_s, full.times_s[::15])
    for name in ("satellite_position", "satellite_attitude"):
        np.testing.assert_array_equal(sparse.fields[name], full.fields[name][::15])
    radius = 6_878_137.0
    phase = full.times_s * math.sqrt(env.planetary_body.gravitational_parameter / radius**3)
    exact = radius * np.column_stack((np.cos(phase), np.sin(phase), np.zeros_like(phase)))
    assert full.satellite_position is not None
    np.testing.assert_allclose(full.satellite_position, exact, atol=1e-4, rtol=0)
    q = full.satellite_attitude
    assert q is not None
    np.testing.assert_allclose(np.linalg.norm(q, axis=1), 1.0, rtol=0, atol=5e-16)
    np.testing.assert_allclose(q[:, 0], np.cos(0.5 * RATE * full.times_s), atol=2e-9, rtol=0)


def test_decimal_steps_without_a_recording_schedule(propagation_backend: SimpleNamespace) -> None:
    # integrate() without record_every exposes accepted endpoints directly.
    # At 0.1 s, a running sum used to produce a 7 ps extra final step and
    # interpolate most of the regular output even at one row per step.
    env, state = _environment_and_state()
    dt = 0.1
    solver = propagation_backend.propagation.CoupledDOP853Propagator(dt)
    times, _ = solver.integrate(state, Satellite(_geometry()), env, DynamicsConfig(), tf=200.0)
    np.testing.assert_array_equal(times, np.arange(2001) * dt)
