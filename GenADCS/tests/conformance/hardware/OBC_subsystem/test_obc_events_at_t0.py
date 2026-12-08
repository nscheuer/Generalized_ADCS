"""OBC events at t=0 and at a switch tick reach the ADCS on the same tick.

Every backend and solver runs one order on each tick, t=0 included: the OBC
steps and applies its masks, then the ADCS state machine takes the OBC's
command and applies its mode masks, then the sensors are sampled and the
controller runs. The expected values follow from that order and are written
out here, not taken from another backend:

- An FDIR rate monitor that trips at t=0 puts the OBC in ``safe_mode``, whose
  binding puts the ADCS in ``detumble`` at t=0. ``detumble`` enables the
  magnetorquers that the initial mode masks off, and its B-cross law
  ``m = k (w x B) / |B|^2`` commands a dipole at t=0 from the t=0 readings.
- A timeline telecommand at t=0 moves the OBC from ``x`` to ``y``, so the ADCS
  is in mode ``b`` (index 1) from row 0, and the magnetometer that ``y`` masks
  off gives no reading at t=0.
- The same telecommand at t=1 s masks the magnetometer from the t=1 s sample
  on; the sample before it is finite.
- When the ADCS mode switches the magnetometer back on, its mask comes after
  the OBC's and wins, at t=0 and on a later switch tick: every sample is finite.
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
)
from GenADCS.backends.python.hardware import (
    ADCSMode,
    ADCSStateMachine,
    AngularRateMonitor,
    BCross,
    FDIR,
    Mode,
    NoController,
    OBCStateMachine,
    OBCSubsystem,
    Telecommand,
    Transition,
)
from GenADCS.backends.python.hardware.ADCS_subsystem.sensors import Gyroscope, Magnetometer

BACKENDS = ("Python", "C", "Rust")
PATHS = ("coupled_rk4", "coupled_dop853", "split")
DT = 0.25
TF = 2.0
IDENTITY = np.array([1.0, 0.0, 0.0, 0.0])
RATE = np.array([0.03, -0.04, 0.12])  # 13 times the FDIR limit below
RADIUS = 6_878_137.0
GAIN = 1.0e-4  # |m| about 0.4 A m^2 here: below the 1 A m^2 limit
MAX_DIPOLE = 1.0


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


def _sensors():
    common = dict(
        position=np.zeros(3), orientation=IDENTITY, misalignment=IDENTITY, bias=np.zeros(3)
    )
    return [
        Gyroscope(saturation_value=10.0, noise=1e-30 * np.eye(3), **common),
        Magnetometer(saturation_value=1.0, noise=1e-30 * np.eye(3), **common),
    ]


def _run(backend: str, path: str, adcs: ADCSSubsystem, obc: OBCSubsystem):
    environment = Environment(planetary_body=Earth(), magnetic_field=IGRF14())
    speed = float(np.sqrt(environment.planetary_body.gravitational_parameter / RADIUS))
    state = State(
        attitude=AttitudeState(orientation=IDENTITY, rates=tuple(RATE)),
        orbit=OrbitalState.from_cartesian(
            position=(RADIUS, 0.0, 0.0),
            velocity=(0.0, 0.6 * speed, 0.8 * speed),
            julian_date=2_461_000.5,
        ),
    )
    satellite = Satellite(
        geometry=SatelliteGeometry(mass=10.0, inertia=0.1 * np.eye(3), panels=[]),
        adcs=adcs,
        obc=obc,
    )
    result = simulate(
        satellite,
        environment,
        DynamicsConfig(forces=[], torques=[]),
        state,
        _solver(path),
        backend=backend,
        resultsformat=ResultsFormat(
            N=1,
            obc_mode=True,
            adcs_mode=True,
            commanded_magnetic_dipole=True,
            magnetometer_reading=True,
        ),
    )
    sat = result.satellites["sat_000"]
    rows = len(sat.times_s)
    assert rows == int(TF / DT) + 1
    field = np.asarray(sat.magnetometer_reading, dtype=np.float64).reshape(rows, -1)[:, :3]
    return (
        np.asarray(sat.obc_mode, dtype=np.float64)[:, 0],
        np.asarray(sat.adcs_mode, dtype=np.float64)[:, 0],
        np.asarray(sat.commanded_magnetic_dipole, dtype=np.float64),
        field,
    )


def _telecommand_case(t_go: float, b_sensors: dict | None = None):
    adcs = ADCSSubsystem(
        sensors=_sensors(),
        N=1,
        state_machine=ADCSStateMachine(
            initial="a", modes=[ADCSMode("a"), ADCSMode("b", sensors=b_sensors or {})]
        ),
    )
    obc = OBCSubsystem(
        N=1,
        state_machine=OBCStateMachine(
            initial="x",
            modes=[
                Mode("x", bindings={"adcs": "a"}),
                Mode("y", bindings={"adcs": "b", "sensors": {"Magnetometer": False}}),
            ],
            transitions=[Transition("x", "y", Telecommand("GO"))],
        ),
        timeline=[(t_go, "GO")],
    )
    return adcs, obc


@pytest.mark.parametrize("path", PATHS)
@pytest.mark.parametrize("backend", BACKENDS)
def test_fdir_trip_at_t0_commands_the_safe_mode_at_t0(backend: str, path: str) -> None:
    adcs = ADCSSubsystem(
        magnetorquers=[
            Magnetorquer((0.0, 0.0, 0.0), tuple(axis), MAX_DIPOLE) for axis in np.eye(3)
        ],
        sensors=_sensors(),
        N=1,
        state_machine=ADCSStateMachine(
            initial="point",
            modes=[
                ADCSMode("point", controller=NoController(), actuators={"Magnetorquer": False}),
                ADCSMode("detumble", controller=BCross(gain=GAIN), actuators={"Magnetorquer": True}),
            ],
        ),
    )
    obc = OBCSubsystem(
        N=1,
        state_machine=OBCStateMachine(
            initial="nominal",
            modes=[
                Mode("nominal", bindings={"adcs": "point"}),
                Mode("safe_mode", bindings={"adcs": "detumble"}),
            ],
            transitions=[],
        ),
        fdir=FDIR([AngularRateMonitor(0.01)]),
    )
    obc_mode, adcs_mode, dipole, field = _run(backend, path, adcs, obc)

    assert obc_mode[0] == 1  # safe_mode
    assert adcs_mode[0] == 1  # detumble
    # B-cross on the t=0 readings; the gyro reads the initial rate.
    expected = GAIN * np.cross(RATE, field[0]) / np.dot(field[0], field[0])
    assert 0.1 < np.max(np.abs(expected)) < MAX_DIPOLE
    np.testing.assert_allclose(dipole[0], expected, rtol=1e-9, atol=1e-12)
    # The magnetorquers stay enabled: the command is nonzero on every tick.
    assert np.all(np.linalg.norm(dipole, axis=1) > 1e-2)


@pytest.mark.parametrize("path", PATHS)
@pytest.mark.parametrize("backend", BACKENDS)
def test_timeline_telecommand_at_t0_binds_the_adcs_mode_and_masks_at_t0(
    backend: str, path: str
) -> None:
    obc_mode, adcs_mode, _, field = _run(backend, path, *_telecommand_case(0.0))

    np.testing.assert_array_equal(obc_mode, np.ones_like(obc_mode))
    np.testing.assert_array_equal(adcs_mode, np.ones_like(adcs_mode))
    assert np.all(np.isnan(field))


@pytest.mark.parametrize("path", PATHS)
@pytest.mark.parametrize("backend", BACKENDS)
def test_switch_tick_samples_with_the_new_masks(backend: str, path: str) -> None:
    obc_mode, adcs_mode, _, field = _run(backend, path, *_telecommand_case(1.0))

    switch = int(round(1.0 / DT))
    expected_mode = (np.arange(len(adcs_mode)) >= switch).astype(np.float64)
    np.testing.assert_array_equal(obc_mode, expected_mode)
    np.testing.assert_array_equal(adcs_mode, expected_mode)
    assert np.all(np.isfinite(field[:switch]))
    assert np.all(np.isnan(field[switch:]))


@pytest.mark.parametrize("t_go", (0.0, 1.0))
@pytest.mark.parametrize("path", PATHS)
@pytest.mark.parametrize("backend", BACKENDS)
def test_adcs_mode_masks_come_after_obc_masks(backend: str, path: str, t_go: float) -> None:
    case = _telecommand_case(t_go, b_sensors={"Magnetometer": True})
    _, adcs_mode, _, field = _run(backend, path, *case)

    assert adcs_mode[-1] == 1
    assert np.all(np.isfinite(field))
