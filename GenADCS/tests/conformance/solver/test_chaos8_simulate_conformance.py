"""``CHAOS8`` as the magnetic field of ``simulate()`` on every backend.

The noise-free magnetometer reading at t = 0 with the body axes on the
inertial axes is the model field at the initial position. It is compared with
a value computed outside GenADCS: chaosmagpy 0.16 evaluating the official
``CHAOS-8.7.mat`` spline model (time-dependent field to degree 20, plus the
static field to degree 185 when requested) at the geocentric ITRS point, with
skyfield 1.55 ``itrs.rotation_at(ts.ut1_jd(utc_jd))`` for the rotation from
GCRF and back (the models use the UTC date as UT1). The recorded
``magnetic_field`` column is rebuilt in shared Python code after the run, so
the sensor path is what exercises each backend's own evaluation.

A second test checks that C++ and Rust reproduce the Python readings along
the orbit.
"""

from functools import lru_cache

import numpy as np
import pytest

from GenADCS import (
    ADCSSubsystem,
    AttitudeSolver,
    AttitudeState,
    CHAOS8,
    CoupledDOP853Propagator,
    CoupledRK4Propagator,
    CoupledSolver,
    DynamicsConfig,
    Earth,
    Environment,
    KeplerianOrbitalPropagator,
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
from GenADCS.backends.python.hardware.ADCS_subsystem.sensors import Magnetometer

BACKENDS = ("Python", "C", "Rust")
SOLVERS = ("rk4", "dop853", "split")
IDENTITY = np.array([1.0, 0.0, 0.0, 0.0])
POSITION_M = (-5_000_000.0, -3_000_000.0, 4_200_000.0)
VELOCITY_M_S = (3_000.0, -6_000.0, -700.0)
EPOCH_UTC_JD = 2_460_310.5  # 2024-01-01T00:00 UTC
DT = 1.0
TF = 60.0
# Field in GCRF [nT] at POSITION_M and EPOCH_UTC_JD from chaosmagpy (see above).
REFERENCE_NT = {
    False: (29607.692139, 19427.447129, 276.262266),
    True: (29607.560751, 19427.384677, 276.061699),
}


def _solver(name: str) -> CoupledSolver | Solver:
    if name == "split":
        return Solver(
            orbital=OrbitalSolver(KeplerianOrbitalPropagator(DT)),
            attitude=AttitudeSolver(RK4AttitudePropagator(DT)),
            tf=TF,
            progress=False,
        )
    propagator = CoupledRK4Propagator if name == "rk4" else CoupledDOP853Propagator
    return CoupledSolver(propagator(DT), tf=TF, progress=False)


@lru_cache(maxsize=None)
def _clean_readings(include_static: bool, solver_name: str, backend: str) -> np.ndarray:
    magnetometer = Magnetometer(
        np.zeros(3), IDENTITY, IDENTITY, 1.0, np.eye(3) * 1e-18, np.zeros(3)
    )
    satellite = Satellite(
        SatelliteGeometry(mass=6.0, inertia=np.diag((0.08, 0.06, 0.03)), panels=[]),
        ADCSSubsystem(sensors=[magnetometer]),
    )
    result = simulate(
        satellite,
        Environment(planetary_body=Earth(), magnetic_field=CHAOS8(include_static)),
        DynamicsConfig(forces=[], torques=[]),
        State(
            AttitudeState(IDENTITY, (0.01, -0.02, 0.015)),
            OrbitalState.from_cartesian(POSITION_M, VELOCITY_M_S, EPOCH_UTC_JD),
        ),
        _solver(solver_name),
        backend=backend,
        resultsformat=ResultsFormat(magnetometer_clean=True),
    )
    return result.satellites["sat_000"].fields["magnetometer_clean"]


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("solver_name", SOLVERS)
@pytest.mark.parametrize("include_static", (False, True), ids=("core", "core+static"))
def test_first_reading_matches_chaosmagpy(
    include_static: bool, solver_name: str, backend: str
) -> None:
    reading_nt = _clean_readings(include_static, solver_name, backend)[0] * 1e9
    # skyfield uses IAU 2000A/2006 and GenADCS a shorter precession-nutation
    # series, so the two rotations differ by up to a few microradians: up to
    # 0.1 nT on a 35,000 nT field. Worst seen 0.009 nT.
    np.testing.assert_allclose(
        reading_nt, REFERENCE_NT[include_static], rtol=0.0, atol=0.2
    )
    # The static field moves the answer by less than that budget here, so the
    # switch itself is checked on the difference, which the frames cancel in.
    static_part = np.subtract(REFERENCE_NT[True], REFERENCE_NT[False])
    difference = (
        _clean_readings(True, solver_name, backend)[0]
        - _clean_readings(False, solver_name, backend)[0]
    ) * 1e9
    # Worst seen 1.4e-6 nT (the reference is tabulated to six decimals).
    np.testing.assert_allclose(difference, static_part, rtol=0.0, atol=1e-3)


@pytest.mark.parametrize("solver_name", SOLVERS)
@pytest.mark.parametrize("include_static", (False, True), ids=("core", "core+static"))
def test_readings_agree_across_backends(include_static: bool, solver_name: str) -> None:
    python = _clean_readings(include_static, solver_name, "Python")
    assert python.shape == (int(round(TF / DT)) + 1, 3)
    # The satellite turns and moves 450 km, so the reading changes by microtesla.
    assert np.abs(python[-1] - python[0]).max() > 1e-6
    for backend in ("C", "Rust"):
        np.testing.assert_allclose(
            _clean_readings(include_static, solver_name, backend),
            python,
            rtol=0.0,
            atol=1e-13,  # tesla; worst seen 6e-17
            err_msg=backend,
        )
