"""``LunisolarForceModel`` through ``simulate()`` on every backend.

The orbit flown with the Sun and Moon is compared with an independent
integration: ``scipy.integrate.solve_ivp`` (DOP853, tight tolerances) on a
NumPy right-hand side with the point-mass third-body formula

    a = sum_k GM_k ((s_k - r) / |s_k - r|^3 - s_k / |s_k|^3)

(direct attraction minus the attraction on the Earth), and Sun and Moon
positions from jplephem 2.24 reading DE421, tabulated below.

The recorded ``lunisolar_force`` column is built after the run by shared
Python code, so it is checked once per backend but says nothing about the
native dynamics; the trajectory does.
"""

import math
from functools import cache

import numpy as np
import pytest
from scipy.integrate import solve_ivp

from GenADCS import (
    DE421,
    AttitudeState,
    CoupledDOP853Propagator,
    CoupledRK4Propagator,
    CoupledSolver,
    DynamicsConfig,
    Environment,
    OrbitalState,
    ResultsFormat,
    Satellite,
    SatelliteGeometry,
    State,
    simulate,
)
from GenADCS.backends.python.dynamics import LunisolarForceModel
from GenADCS.tests.conformance._oracles import import_oracle

BACKENDS = ("Python", "C", "Rust")
SOLVERS = ("rk4", "dop853")
EPOCH_UTC_JD = 2_461_000.5
TF_S = 3600.0
DT_S = 10.0
EVERY = 90  # rows at 0, 900, ..., 3600 s
MASS_KG = 12.0

# Earth GM: the value the backends fly, the IERS Conventions (2010)
# section 1.2 TT-compatible constant the Earth body carries.
EARTH_GM = 3.986004415e14
# GM of the Sun and Moon as the model's source states them: the DE405 solar
# value and the DE421 lunar value.
MODEL_GM = (1.32712440018e20, 4.902800076e12)
# GM of the Sun and Moon used in DE421 (Folkner, Williams and Boggs, "The
# Planetary and Lunar Ephemeris DE 421," IPN Progress Report 42-178, 2009,
# Table 1: Sun 132712440040.944 and Moon 4902.800076 km^3/s^2).
DE421_GM = (1.32712440040944e20, 4.902800076e12)

# (seconds after the epoch, Sun [m], Moon [m]): geocentric ICRF positions from
# jplephem 2.24 on de421.bsp at TDB = UTC + 69.184 s + (0.001657 sin g +
# 0.000014 sin 2g) s, g = 357.53 deg + 0.98560028 deg (JD_TT - 2451545.0).
# Sun = [0,10] - [0,3] - [3,399]; Moon = [3,301] - [3,399]. The test
# ``test_table_matches_jplephem`` recomputes it when jplephem is installed.
SUN_MOON_TABLE = (
    (0.0, (-77081974688.484, -115708519915.241, -50157599770.741), (-162447929.455, -326373932.725, -179675857.037)),
    (900.0, (-77058653050.914, -115721257562.678, -50163121590.143), (-161643776.942, -326684913.812, -179822336.945)),
    (1800.0, (-77035328838.275, -115733991338.172, -50168641728.865), (-160838853.093, -326994325.113, -179967949.083)),
    (2700.0, (-77012002051.374, -115746721241.256, -50174160186.704), (-160033161.807, -327302165.034, -180112692.694)),
    (3600.0, (-76988672691.018, -115759447271.462, -50179676963.455), (-159226706.986, -327608431.990, -180256567.026)),
)
_NODES = np.array([row[0] for row in SUN_MOON_TABLE])
_SUN = np.array([row[1] for row in SUN_MOON_TABLE])
_MOON = np.array([row[2] for row in SUN_MOON_TABLE])

# The Sun and Moon move the satellite by 8 m (LEO) and 40 m (GEO radius) in
# the hour. Tolerances are set by the scipy reference itself (rtol 1e-13 on a
# 4e7 m radius is 4e-6 m); worst seen 2.5e-6 m.
TOLERANCE_M = 1e-4
ABSOLUTE_TOLERANCE_M = 1e-4

# name: (radius [m], inclination [rad]). Circular orbits starting on +x.
ORBITS = {
    "leo": (6_878_137.0, math.radians(51.6)),
    "geo_radius": (42_164_000.0, math.radians(28.5)),
}


def _interpolate(table: np.ndarray, time_s: float) -> np.ndarray:
    """Quartic through the five tabulated positions.

    The Moon moves through 0.55 deg in the hour, so the interpolation error is
    far below a millimetre.
    """
    weights = np.ones(5)
    for j in range(5):
        for k in range(5):
            if j != k:
                weights[j] *= (time_s - _NODES[k]) / (_NODES[j] - _NODES[k])
    return weights @ table


def _third_body_acceleration(
    position: np.ndarray, time_s: float, gm: tuple[float, float]
) -> np.ndarray:
    acceleration = np.zeros(3)
    for table, body_gm in zip((_SUN, _MOON), gm):
        body = _interpolate(table, time_s)
        offset = body - position
        acceleration += body_gm * (
            offset / np.linalg.norm(offset) ** 3 - body / np.linalg.norm(body) ** 3
        )
    return acceleration


def _initial(orbit: str) -> tuple[np.ndarray, np.ndarray]:
    radius, inclination = ORBITS[orbit]
    speed = math.sqrt(EARTH_GM / radius)
    return (
        np.array([radius, 0.0, 0.0]),
        speed * np.array([0.0, math.cos(inclination), math.sin(inclination)]),
    )


@cache
def _reference(orbit: str, gm: tuple[float, float] | None) -> np.ndarray:
    """Positions at the table times from scipy; ``gm=None`` is two-body only."""

    def rhs(time_s: float, y: np.ndarray) -> np.ndarray:
        position = y[:3]
        acceleration = -EARTH_GM * position / np.linalg.norm(position) ** 3
        if gm is not None:
            acceleration = acceleration + _third_body_acceleration(position, time_s, gm)
        return np.concatenate((y[3:], acceleration))

    solution = solve_ivp(
        rhs,
        (0.0, TF_S),
        np.concatenate(_initial(orbit)),
        method="DOP853",
        t_eval=_NODES,
        rtol=1e-13,
        atol=1e-9,
    )
    assert solution.success
    return solution.y[:3].T


@cache
def _simulated(orbit: str, solver: str, backend: str, lunisolar: bool) -> dict[str, np.ndarray]:
    environment = Environment(ephemeris=DE421())
    geometry = SatelliteGeometry(mass=MASS_KG, inertia=np.diag((0.13, 0.10, 0.05)))
    forces = [LunisolarForceModel(geometry, environment.ephemeris)] if lunisolar else []
    position, velocity = _initial(orbit)
    # DOP853 is adaptive (default rtol 1e-9, about 1 cm per hour in LEO), so
    # it is held to the 10 s grid with a tight tolerance.
    propagator = (
        CoupledRK4Propagator(DT_S)
        if solver == "rk4"
        else CoupledDOP853Propagator(DT_S, rtol=1e-13, max_step=DT_S)
    )
    result = simulate(
        Satellite(geometry),
        environment,
        DynamicsConfig(forces=forces, torques=[]),
        State(
            AttitudeState([1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0]),
            OrbitalState.from_cartesian(position, velocity, EPOCH_UTC_JD),
        ),
        CoupledSolver(propagator, tf=TF_S, progress=False),
        backend=backend,
        resultsformat=ResultsFormat(
            N=EVERY, satellite_position=True, lunisolar_force=lunisolar
        ),
    ).satellites["sat_000"]
    np.testing.assert_allclose(result.times_s, _NODES, rtol=0.0, atol=1e-9)
    return result.fields


def _perturbation_error(orbit: str, solver: str, backend: str, gm: tuple[float, float]) -> float:
    """Largest difference [m] in the displacement caused by the Sun and Moon."""
    simulated = (
        _simulated(orbit, solver, backend, True)["satellite_position"]
        - _simulated(orbit, solver, backend, False)["satellite_position"]
    )
    reference = _reference(orbit, gm) - _reference(orbit, None)
    # The displacement is metres, not rounding noise, so the check has teeth.
    assert np.linalg.norm(reference[-1]) > 2.0
    return float(np.linalg.norm(simulated - reference, axis=1).max())


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("solver", SOLVERS)
@pytest.mark.parametrize("orbit", ORBITS)
def test_lunisolar_displacement_matches_point_mass_reference(
    orbit: str, solver: str, backend: str
) -> None:
    # Differencing the runs with and without the force removes each
    # integrator's own two-body error, so one tolerance serves both solvers.
    assert _perturbation_error(orbit, solver, backend, MODEL_GM) < TOLERANCE_M


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("orbit", ORBITS)
def test_lunisolar_orbit_matches_scipy_reference(orbit: str, backend: str) -> None:
    """Absolute position against scipy with the fixed-step DOP853 solver."""
    simulated = _simulated(orbit, "dop853", backend, True)["satellite_position"]
    error = np.linalg.norm(simulated - _reference(orbit, MODEL_GM), axis=1)
    assert error.max() < ABSOLUTE_TOLERANCE_M


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("orbit", ORBITS)
def test_recorded_lunisolar_force_matches_point_mass_formula(
    orbit: str, backend: str
) -> None:
    fields = _simulated(orbit, "dop853", backend, True)
    expected = np.array(
        [
            MASS_KG * _third_body_acceleration(position, time_s, MODEL_GM)
            for time_s, position in zip(_NODES, fields["satellite_position"])
        ]
    )
    size = np.linalg.norm(expected, axis=1)
    assert size.min() > 5e-6  # newtons
    error = np.linalg.norm(fields["lunisolar_force"] - expected, axis=1) / size
    # The model holds TDB as one float64 Julian date (47 microsecond steps,
    # up to 0.5 m of solar motion); worst seen 6.5e-11.
    assert error.max() < 1e-8


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("orbit", ORBITS)
def test_lunisolar_displacement_matches_reference_with_de421_gm(
    orbit: str, backend: str
) -> None:
    # Both GMs of the ephemeris the model is used with. The lunar value is the
    # model's own; the solar one is 1.7e-10 larger (DE405 against DE421),
    # far too little to see here. With the former lunar GM, 4.9048695e12
    # m^3/s^2 (0.042% high), the two references differ by 2.4 mm (LEO) and
    # 10 mm (GEO radius) and this test failed.
    assert _perturbation_error(orbit, "dop853", backend, DE421_GM) < TOLERANCE_M


def test_table_matches_jplephem() -> None:
    spk = import_oracle("jplephem.spk")
    kernel = spk.SPK.open(str(DE421._packaged_ephemeris_path()))
    try:
        for time_s, sun, moon in SUN_MOON_TABLE:
            tt_s = time_s + 37.0 + 32.184
            g = math.radians(
                357.53 + 0.98560028 * (EPOCH_UTC_JD + tt_s / 86400.0 - 2451545.0)
            )
            tdb_s = tt_s + 0.001657 * math.sin(g) + 0.000014 * math.sin(2.0 * g)
            fraction = tdb_s / 86400.0
            earth = kernel[3, 399].compute(EPOCH_UTC_JD, fraction)
            barycentre = kernel[0, 3].compute(EPOCH_UTC_JD, fraction)
            sun_now = 1e3 * (kernel[0, 10].compute(EPOCH_UTC_JD, fraction) - barycentre - earth)
            moon_now = 1e3 * (kernel[3, 301].compute(EPOCH_UTC_JD, fraction) - earth)
            np.testing.assert_allclose(sun_now, sun, rtol=0.0, atol=2e-3)
            np.testing.assert_allclose(moon_now, moon, rtol=0.0, atol=2e-3)
    finally:
        kernel.close()
