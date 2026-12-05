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
from numba.core.errors import TypingError, UnsupportedBytecodeError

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

# Python's coupled DOP853 kernel does not compile yet: Numba rejects a
# conditional expression inside a long call, and record_control_row gets one
# argument more than it takes. That is a separate issue; remove this marker once
# the kernel compiles (the case passes then).
BACKENDS = (
    pytest.param(
        "Python",
        marks=pytest.mark.xfail(raises=(UnsupportedBytecodeError, TypingError),
                                reason="Numba rejects the coupled DOP853 kernel"),
    ),
    "C",
    "Rust",
)


def _orbit(earth):
    radius = 6_878_137.0
    speed = math.sqrt(earth.gravitational_parameter / radius)
    return OrbitalState.from_cartesian(
        (radius, 0.0, 0.0), (0.0, speed * math.cos(1.0), speed * math.sin(1.0)),
        julian_date=2_461_000.5,
    )


def _bdot_run(backend, dt, n, tf):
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
        CoupledSolver(CoupledDOP853Propagator(dt=dt), tf=tf, progress=False),
        backend=backend,
        resultsformat=ResultsFormat(N=n, magnetometer_clean=True, commanded_magnetic_dipole=True),
    ).satellites["sat_000"]


@pytest.mark.parametrize("backend", BACKENDS)
def test_dop853_bdot_commands_on_every_tick_past_2_23_steps(backend):
    # A 10 us dt with a 1 s control tick (N = 100,000) reaches 4e7 steps in
    # 400 ticks.
    result = _bdot_run(backend, dt=1e-5, n=100_000, tf=400.0)
    t = np.asarray(result.times_s, dtype=float)
    np.testing.assert_array_equal(t, np.arange(401.0))
    dipole = np.asarray(result.commanded_magnetic_dipole, dtype=float)
    updated = np.any(np.diff(dipole, axis=0) != 0.0, axis=1)
    assert int(updated.sum()) == 400
