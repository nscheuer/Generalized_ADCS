"""CoupledDOP853 runs a control tick on every tick past 2^23 steps.

Elapsed time over dt is a whole number only to within an ulp of the step
count, and that ulp exceeds 1e-9 past 2^23 (8.4e6) steps. The expected values
do not come from any backend: B-dot computes a new dipole on each control tick
from a changing field, so consecutive commanded dipoles differ on all
tf / (N * dt) ticks.
"""

import math

import numpy as np
import pytest

from GenADCS import (
    IGRF14,
    ADCSSubsystem,
    AttitudeState,
    CoupledDOP853Propagator,
    CoupledSolver,
    DynamicsConfig,
    Earth,
    Environment,
    Magnetorquer,
    OrbitalState,
    ResultsFormat,
    Satellite,
    SatelliteGeometry,
    State,
    simulate,
)
from GenADCS.backends.python.hardware import ADCSMode, ADCSStateMachine, BDot
from GenADCS.backends.python.hardware.ADCS_subsystem.goals import NoGoal
from GenADCS.backends.python.hardware.ADCS_subsystem.sensors import Magnetometer

BACKENDS = ("Python", "C", "Rust")


def _orbit(earth):
    radius = 6_878_137.0
    speed = math.sqrt(earth.gravitational_parameter / radius)
    return OrbitalState.from_cartesian(
        (radius, 0.0, 0.0), (0.0, speed * math.cos(1.0), speed * math.sin(1.0)),
        julian_date=2_461_000.5,
    )


def _bdot_run(backend: str, dt: float, n: int, tf: float, stride: int | None = None):
    identity = np.array([1.0, 0.0, 0.0, 0.0])
    magnetometer = Magnetometer(
        position=np.zeros(3), orientation=identity, misalignment=identity,
        saturation_value=1.0, noise=1e-30 * np.eye(3), bias=np.zeros(3),
    )
    adcs = ADCSSubsystem(
        magnetorquers=[Magnetorquer((0.0, 0.0, 0.0), tuple(axis), 0.3) for axis in np.eye(3)],
        sensors=[magnetometer],
        N=n,
        state_machine=ADCSStateMachine(
            initial="detumble",
            modes=[ADCSMode("detumble", goal=NoGoal(), controller=BDot(gain=3e4))],
        ),
    )
    earth = Earth()
    state = State(
        attitude=AttitudeState(orientation=(1.0, 0.0, 0.0, 0.0), rates=(0.06, -0.05, 0.04)),
        orbit=_orbit(earth),
    )
    return simulate(
        Satellite(geometry=SatelliteGeometry(mass=6.0, inertia=np.diag((0.08, 0.06, 0.03)), panels=[]),
                  adcs=adcs),
        Environment(planetary_body=earth, magnetic_field=IGRF14()),
        DynamicsConfig(forces=[], torques=[]),
        state,
        CoupledSolver(CoupledDOP853Propagator(dt=dt, max_step=np.inf), tf=tf, progress=False),
        backend=backend,
        resultsformat=ResultsFormat(
            N=n if stride is None else stride,
            magnetometer_clean=True,
            commanded_magnetic_dipole=True,
            satellite_position=True,
            satellite_attitude=True,
        ),
    ).satellites["sat_000"]


@pytest.mark.parametrize("backend", BACKENDS)
def test_dop853_bdot_commands_on_every_tick_past_2_23_steps(backend):
    # A 10 us dt with a 1 s control tick (N = 100,000) reaches 4e7 steps in
    # 400 ticks. Allow the solver to grow to the control interval.
    dt, n, tf = 1e-5, 100_000, 400.0
    result = _bdot_run(backend, dt=dt, n=n, tf=tf)
    # Row k ends plant step k * n. Rounding n * dt to one second first
    # changes some timestamps by one ulp, starting at step 300,000.
    steps = np.arange(401, dtype=np.int64) * n
    expected = steps * dt
    expected[-1] = tf
    np.testing.assert_array_equal(result.times_s, expected)
    dipole = np.asarray(result.commanded_magnetic_dipole, dtype=float)
    updated = np.any(np.diff(dipole, axis=0) != 0.0, axis=1)
    assert int(updated.sum()) == 400


@pytest.mark.parametrize("backend", BACKENDS)
def test_reporting_between_ticks_does_not_change_control(backend: str) -> None:
    # Include output-only rows and coincident controls, then a partial interval.
    dense = _bdot_run(backend, dt=0.125, n=11, tf=41.125, stride=1)
    sparse = _bdot_run(backend, dt=0.125, n=11, tf=41.125, stride=7)
    np.testing.assert_array_equal(sparse.times_s, dense.times_s[::7])
    for field in (
        "satellite_position",
        "satellite_attitude",
        "commanded_magnetic_dipole",
        "magnetometer_clean",
    ):
        np.testing.assert_array_equal(sparse.fields[field], dense.fields[field][::7])
    commands = dense.commanded_magnetic_dipole
    assert commands is not None
    assert np.count_nonzero(np.any(np.diff(commands, axis=0) != 0.0, axis=1)) == 329 // 11
