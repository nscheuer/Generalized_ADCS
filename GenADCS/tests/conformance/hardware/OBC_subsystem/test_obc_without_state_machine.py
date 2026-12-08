"""``OBCSubsystem`` without a state machine runs on every backend and solver.

``state_machine`` is optional. The state machine is what gives the OBC its
modes: without one there is no mode to be in, no transition for a telecommand
or an FDIR fault to take, and no ADCS mode or goal to command. Such an OBC
therefore changes nothing, whatever its cadence, FDIR or timeline.

Expected values are derived here, not taken from another backend:

- No controller, no disturbance torques, spherical inertia: the body rate stays
  constant, the attitude is a rotation by ``|w| t`` about the rate axis, and the
  orbit is the circular two-body orbit. The same holds for each satellite of a
  constellation.
- With a B-dot controller the command still follows the law
  ``m_k = -k (B_k - B_{k-1}) / dt`` on that backend's own magnetometer readings,
  with ``m_0 = 0`` because the first tick only stores ``B``. The kinetic energy
  ``T = J |w|^2 / 2`` then falls: for the continuous law
  ``dT/dt = w . (m x B) = -k |w x B|^2 <= 0``.
- A backend returns exactly the same rows with such an OBC as it does with
  ``obc=None``, also when the OBC cadence differs from the ADCS and output
  cadences. Each backend is compared with itself.
"""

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
    Earth,
    Environment,
    IGRF14,
    KeplerianOrbitalPropagator,
    Magnetorquer,
    OrbitalSolver,
    OrbitalState,
    RK4AttitudePropagator,
    ResultsFormat,
    Satellite,
    SatelliteGeometry,
    Solver,
    State,
    simulate,
    simulate_constellation,
)
from GenADCS.backends.python.hardware import BDot
from GenADCS.backends.python.hardware.ADCS_subsystem.sensors import Magnetometer
from GenADCS.backends.python.hardware.OBC_subsystem import (
    AngularRateMonitor,
    FDIR,
    OBCSubsystem,
)

BACKENDS = ("Python", "C", "Rust")
PATHS = ("coupled_rk4", "coupled_dop853", "split")
DT = 0.25
TF = 20.0
INERTIA = 0.1
RATE = np.array([0.03, -0.04, 0.12])  # |w| = 0.13 rad/s
RADIUS = 6_878_137.0
GAIN = 5.0e4
MAX_DIPOLE = 1.0
IDENTITY = np.array([1.0, 0.0, 0.0, 0.0])

# The rate is 13 times the FDIR limit, and the telecommands fall on OBC ticks:
# with a state machine each of these would act.
OBCS = {
    "plain": lambda: OBCSubsystem(),
    "cadence": lambda: OBCSubsystem(N=3),
    "fdir": lambda: OBCSubsystem(fdir=FDIR([AngularRateMonitor(0.01)])),
    "timeline": lambda: OBCSubsystem(timeline=[(0.0, "GO"), (1.0, "GO")]),
}


def _solver(path: str):
    if path == "split":
        return Solver(
            orbital=OrbitalSolver(KeplerianOrbitalPropagator(dt=DT)),
            attitude=AttitudeSolver(RK4AttitudePropagator(dt=DT)),
            tf=TF,
            progress=False,
        )
    if path == "coupled_dop853":
        propagator = CoupledDOP853Propagator(dt=DT, rtol=1e-11, atol=1e-13)
    else:
        propagator = CoupledRK4Propagator(dt=DT)
    return CoupledSolver(propagator, tf=TF, progress=False)


def _setup(obc: OBCSubsystem | None, adcs: ADCSSubsystem | None):
    """Satellite, environment, initial state and mean motion of its circular orbit."""
    environment = Environment(planetary_body=Earth(), magnetic_field=IGRF14())
    mu = environment.planetary_body.gravitational_parameter
    speed = float(np.sqrt(mu / RADIUS))
    state = State(
        attitude=AttitudeState(orientation=IDENTITY, rates=tuple(RATE)),
        orbit=OrbitalState.from_cartesian(
            position=(RADIUS, 0.0, 0.0),
            velocity=(0.0, 0.6 * speed, 0.8 * speed),
            julian_date=2_461_000.5,
        ),
    )
    geometry = SatelliteGeometry(mass=10.0, inertia=INERTIA * np.eye(3), panels=[])
    if adcs is None:
        satellite = Satellite(geometry=geometry, obc=obc)
    else:
        satellite = Satellite(geometry=geometry, adcs=adcs, obc=obc)
    return satellite, environment, state, speed / RADIUS


def _run(
    backend: str,
    path: str,
    obc: OBCSubsystem | None,
    adcs: ADCSSubsystem | None,
    resultsformat: ResultsFormat,
):
    satellite, environment, state, mean_motion = _setup(obc, adcs)
    result = simulate(
        satellite,
        environment,
        DynamicsConfig(forces=[], torques=[]),
        state,
        _solver(path),
        backend=backend,
        resultsformat=resultsformat,
    )
    return result.satellites["sat_000"], mean_motion


def _assert_free_motion(sat, mean_motion: float) -> None:
    times = np.asarray(sat.times_s, dtype=np.float64)
    np.testing.assert_allclose(times, np.arange(0.0, TF + 0.5 * DT, DT), atol=1e-12)

    np.testing.assert_allclose(
        sat.satellite_rate, np.tile(RATE, (len(times), 1)), atol=1e-13
    )

    # Rotation by |w| t about w / |w|. The sign of the vector part depends on the
    # quaternion convention, so compare the scalar part and the axis direction.
    # RK4 at |w| dt = 0.0325 rad is good to about 1e-9 over 80 steps.
    attitude = np.asarray(sat.satellite_attitude, dtype=np.float64)
    rate_norm = float(np.linalg.norm(RATE))
    half_angle = 0.5 * rate_norm * times
    np.testing.assert_allclose(attitude[:, 0], np.cos(half_angle), atol=5e-9)
    np.testing.assert_allclose(
        np.abs(attitude[:, 1:] @ (RATE / rate_norm)),
        np.abs(np.sin(half_angle)),
        atol=5e-9,
    )

    phase = mean_motion * times
    orbit = RADIUS * (
        np.outer(np.cos(phase), (1.0, 0.0, 0.0))
        + np.outer(np.sin(phase), (0.0, 0.6, 0.8))
    )
    np.testing.assert_allclose(sat.satellite_position, orbit, atol=1e-5)


FREE_MOTION_FORMAT = ResultsFormat(
    N=1, satellite_attitude=True, satellite_rate=True, satellite_position=True
)


def _bdot_adcs(n: int) -> ADCSSubsystem:
    magnetometer = Magnetometer(
        position=np.zeros(3),
        orientation=IDENTITY,
        misalignment=IDENTITY,
        saturation_value=1.0,
        noise=1e-30 * np.eye(3),
        bias=np.zeros(3),
    )
    return ADCSSubsystem(
        magnetorquers=[
            Magnetorquer((0.0, 0.0, 0.0), tuple(axis), MAX_DIPOLE) for axis in np.eye(3)
        ],
        sensors=[magnetometer],
        controller=BDot(gain=GAIN),
        N=n,
    )


@pytest.mark.parametrize("obc_kind", tuple(OBCS))
@pytest.mark.parametrize("path", PATHS)
@pytest.mark.parametrize("backend", BACKENDS)
def test_obc_without_state_machine_leaves_free_motion(
    backend: str, path: str, obc_kind: str
) -> None:
    sat, mean_motion = _run(backend, path, OBCS[obc_kind](), None, FREE_MOTION_FORMAT)
    _assert_free_motion(sat, mean_motion)


@pytest.mark.parametrize("backend", BACKENDS)
def test_obc_without_state_machine_leaves_free_motion_in_constellation(
    backend: str,
) -> None:
    satellites, environments, states, mean_motions = zip(
        *(_setup(make_obc(), None) for make_obc in OBCS.values())
    )
    result = simulate_constellation(
        list(satellites),
        environments[0],
        DynamicsConfig(forces=[], torques=[]),
        list(states),
        _solver("coupled_rk4"),
        backend=backend,
        resultsformat=FREE_MOTION_FORMAT,
    )
    assert len(result.satellites) == len(OBCS)
    for sat in result.satellites.values():
        _assert_free_motion(sat, mean_motions[0])


# Python split is left out: it records its first command one tick late, with or
# without an OBC. That is a separate issue from the one tested here.
@pytest.mark.parametrize("obc_kind", tuple(OBCS))
@pytest.mark.parametrize(
    ("backend", "path"),
    tuple((b, p) for b in BACKENDS for p in PATHS if (b, p) != ("Python", "split")),
)
def test_obc_without_state_machine_leaves_bdot_running(
    backend: str, path: str, obc_kind: str
) -> None:
    sat, _ = _run(
        backend,
        path,
        OBCS[obc_kind](),
        _bdot_adcs(1),
        ResultsFormat(
            N=1,
            satellite_rate=True,
            commanded_magnetic_dipole=True,
            magnetometer_reading=True,
        ),
    )

    rate = np.asarray(sat.satellite_rate, dtype=np.float64)
    dipole = np.asarray(sat.commanded_magnetic_dipole, dtype=np.float64)
    field = np.asarray(sat.magnetometer_reading, dtype=np.float64).reshape(
        len(rate), -1
    )
    assert rate.shape == (int(TF / DT) + 1, 3)

    expected = np.zeros_like(dipole)
    expected[1:] = -GAIN * np.diff(field[:, :3], axis=0) / DT
    assert 1e-2 < np.max(np.abs(expected)) < MAX_DIPOLE
    np.testing.assert_allclose(dipole, expected, rtol=1e-9, atol=1e-12)

    # Work-energy theorem with the command held over each step (left sum). The
    # field turns 0.0325 rad per step in the body frame, so the sum is good to a
    # few percent.
    energy = 0.5 * INERTIA * np.sum(rate * rate, axis=1)
    power = np.einsum("ij,ij->i", rate, np.cross(dipole, field[:, :3]))
    work = DT * np.sum(power[:-1])
    assert np.all(np.diff(energy) <= 1e-12 * energy[0])
    assert work < -1e-3 * energy[0]
    assert energy[-1] - energy[0] == pytest.approx(work, rel=0.02)


@pytest.mark.parametrize("path", PATHS)
@pytest.mark.parametrize("backend", BACKENDS)
def test_obc_without_state_machine_equals_no_obc(backend: str, path: str) -> None:
    # Output every 4 steps, ADCS every 2, OBC every 3: an OBC that took part in
    # the loop would add stops on its own cadence.
    resultsformat = ResultsFormat(
        N=4,
        satellite_attitude=True,
        satellite_rate=True,
        satellite_position=True,
        commanded_magnetic_dipole=True,
    )
    with_obc, _ = _run(backend, path, OBCSubsystem(N=3), _bdot_adcs(2), resultsformat)
    without, _ = _run(backend, path, None, _bdot_adcs(2), resultsformat)

    assert len(without.times_s) == int(TF / (4 * DT)) + 1
    np.testing.assert_array_equal(with_obc.times_s, without.times_s)
    for name in (
        "satellite_attitude",
        "satellite_rate",
        "satellite_position",
        "commanded_magnetic_dipole",
    ):
        np.testing.assert_array_equal(
            getattr(with_obc, name), getattr(without, name), err_msg=name
        )
