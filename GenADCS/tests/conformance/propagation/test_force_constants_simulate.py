"""Force-model constants seen through ``simulate()`` on every backend.

Each case flies the same ten-minute arc twice on one backend, with and
without one force, and compares the displacement that force causes with an
independent integration (``scipy.integrate.solve_ivp``, DOP853) whose
right-hand side is written here from the published formula and published
constants. Nothing is read from GenADCS, so a wrong constant in any backend's
``simulate()`` path moves the result.

* ``two_body``: the arc itself, ``a = -GM r / |r|^3`` with the TT-compatible
  ``GM = 3.986004415e14 m^3/s^2`` (IERS Conventions (2010), sections 1.2 and
  6.1), which is also the GM of EGM2008.
* ``J2`` to ``J6``: ``ZonalForceModel(degrees=(n,))``. The reference is the
  gradient of ``-(GM / r) J_n (R / r)^n P_n(z / r)`` with the EGM2008 scaling
  radius ``R = 6378136.3 m`` and ``J_n = -sqrt(2n + 1) C_n0`` from the
  tide-free EGM2008 coefficient file of ICGEM.
* ``srp``: ``ProjectedAreaSRPForceModel`` on a fully absorbing cube held at
  the identity attitude, for which
  ``a = -(S / c) (au / d)^2 (A / m) (|s_x| + |s_y| + |s_z|) s`` with ``s`` the
  unit vector to the Sun at distance ``d``, ``S = 1361 W/m^2`` (IAU 2015
  Resolution B3), ``c = 299792458 m/s`` and ``au = 149597870700 m``. The Sun's
  position is tabulated from DE421 using jplephem.

Sources and the values copied from them are listed in
``tests/conformance/environment/test_physical_constants.py``.

The Sun and Moon are not flown here: the lunisolar force has its own test
through ``simulate()`` in
``tests/conformance/dynamics/third_body_model/test_lunisolar_simulate.py``.
"""

import math
from functools import cache

import numpy as np
import pytest
from numpy.polynomial import legendre
from scipy.integrate import solve_ivp

from GenADCS import (
    DE421,
    AttitudeState,
    CoupledRK4Propagator,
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
from GenADCS.backends.python.dynamics import (
    ProjectedAreaSRPForceModel,
    ZonalForceModel,
)
from GenADCS.backends.python.hardware.satellite_geometry import SatellitePanel
from GenADCS.tests.conformance._oracles import import_oracle

BACKENDS = ("Python", "C", "Rust")
FORCES = ("J2", "J3", "J4", "J5", "J6", "srp")
EPOCH_UTC_JD = 2_461_000.5
DT_S = 1.0
TF_S = 600.0
EVERY = 150  # rows at 0, 150, ..., 600 s
TIMES = np.arange(0.0, TF_S + 1.0, EVERY * DT_S)

GM_EARTH = 3.986004415e14  # m^3/s^2, TT-compatible; IERS Conventions (2010) sec. 1.2
EARTH_RADIUS = 6_378_136.3  # m, scaling radius of the EGM2008 coefficients
# -sqrt(2n + 1) C_n0 from the tide-free EGM2008 file of ICGEM.
ZONALS = {
    2: math.sqrt(5.0) * 0.484165143790815e-03,
    3: -math.sqrt(7.0) * 0.957161207093473e-06,
    4: -math.sqrt(9.0) * 0.539965866638991e-06,
    5: -math.sqrt(11.0) * 0.686702913736681e-07,
    6: math.sqrt(13.0) * 0.149953927978527e-06,
}
SOLAR_IRRADIANCE = 1361.0  # W/m^2, IAU 2015 Resolution B3
SPEED_OF_LIGHT = 299_792_458.0  # m/s
AU = 149_597_870_700.0  # m

MASS_KG = 4.0
FACE_AREA_M2 = 1.0
# Start 20 degrees south, on the day side (the Sun is near (-0.52, -0.78,
# -0.34) at this epoch), on a near-circular orbit at about 700 km.
POSITION = np.array([-3.70e6, -5.50e6, -2.42e6])
VELOCITY = np.array([5.20e3, -1.40e3, -4.80e3])

# Relative tolerance on the displacement each force causes, and its floor [m]
# for the first rows, where two float64 runs are subtracted. Worst seen, the
# same on all three backends:
#   J2  of 1.6 km: the EGM96 J2 is 4.7e-7 away and the WGS 84 radius 2.2e-7,
#       both far above the tolerance;
#   J3  2.0e-8 of 4.8 m, J4 6.3e-8 of 2.6 m, J5 1.9e-7 of 0.34 m,
#   J6  2.7e-7 of 0.83 m (EGM96 and EGM2008 differ by 2.7e-5 to 6e-3 there);
#   srp 2.7e-7 of 0.36 m (the irradiance itself is known to 7e-4).
TOLERANCE = {"J2": 1e-8, "J3": 1e-6, "J4": 1e-6, "J5": 1e-6, "J6": 1e-6, "srp": 1e-5}
FLOOR_M = 2e-8


# Geocentric Sun [m] at 0, 300, 600 s from UTC JD 2461000.5.
# jplephem 2.24 on de421.bsp at TDB = UTC + 69.184 s + the two
# periodic terms below. Keep the arc test independent of jplephem.
SUN_POSITIONS_M = np.array(
    [
        (-77081974688.484, -115708519915.241, -50157599770.741),
        (-77074201095.462, -115712766227.907, -50159440563.938),
        (-77066427216.263, -115717012110.392, -50161281170.408),
    ]
)


def test_sun_table_matches_jplephem() -> None:
    """Regenerate the independent solar positions when jplephem is installed."""
    spk = import_oracle("jplephem.spk")
    kernel = spk.SPK.open(str(DE421._packaged_ephemeris_path()))
    try:
        rows = []
        for time_s in (0.0, 300.0, 600.0):
            tt_s = time_s + 37.0 + 32.184
            g = math.radians(
                357.53 + 0.98560028 * (EPOCH_UTC_JD + tt_s / 86400.0 - 2451545.0)
            )
            fraction = (tt_s + 0.001657 * math.sin(g) + 0.000014 * math.sin(2.0 * g)) / 86400.0
            sun = kernel[0, 10].compute(EPOCH_UTC_JD, fraction)
            earth = kernel[0, 3].compute(EPOCH_UTC_JD, fraction) + kernel[3, 399].compute(
                EPOCH_UTC_JD, fraction
            )
            rows.append(1e3 * (sun - earth))
        np.testing.assert_allclose(rows, SUN_POSITIONS_M, rtol=0.0, atol=2e-3)
    finally:
        kernel.close()


def _zonal_acceleration(degree: int, position: np.ndarray) -> np.ndarray:
    """Gradient of ``-(GM / r) J_n (R / r)^n P_n(z / r)``."""
    r = float(np.linalg.norm(position))
    u = position[2] / r
    series = np.zeros(degree + 1)
    series[degree] = 1.0
    p = legendre.legval(u, series)
    dp = legendre.legval(u, legendre.legder(series))
    scale = -GM_EARTH * ZONALS[degree] * EARTH_RADIUS**degree
    grad_u = (np.array([0.0, 0.0, 1.0]) - u * position / r) / r
    return scale * (dp * grad_u / r ** (degree + 1) - (degree + 1) * p * position / r ** (degree + 3))


@cache
def _reference(force: str) -> np.ndarray:
    """Positions at ``TIMES`` from the independent integration."""

    def acceleration(time_s: float, position: np.ndarray) -> np.ndarray:
        total = -GM_EARTH * position / np.linalg.norm(position) ** 3
        if force.startswith("J"):
            total = total + _zonal_acceleration(int(force[1]), position)
        elif force == "srp":
            # Parabola through the three ephemeris positions (the Sun moves
            # 18,000 km in the arc; the curvature term is a few metres).
            x = time_s / 300.0
            weights = np.array(
                [0.5 * (x - 1.0) * (x - 2.0), -x * (x - 2.0), 0.5 * x * (x - 1.0)]
            )
            to_sun = weights @ SUN_POSITIONS_M - position
            distance = float(np.linalg.norm(to_sun))
            s = to_sun / distance
            pressure = SOLAR_IRRADIANCE / SPEED_OF_LIGHT * (AU / distance) ** 2
            total = total - pressure * FACE_AREA_M2 / MASS_KG * np.abs(s).sum() * s
        return total

    solution = solve_ivp(
        lambda t, y: np.concatenate((y[3:], acceleration(t, y[:3]))),
        (0.0, TF_S),
        np.concatenate((POSITION, VELOCITY)),
        method="DOP853",
        t_eval=TIMES,
        rtol=1e-13,
        atol=1e-9,
    )
    assert solution.success
    return solution.y[:3].T


def _cube() -> list[SatellitePanel]:
    half = 0.5 * math.pi
    # Euler angles (roll, pitch, yaw) taking +Z to +z, -z, +x, -x, +y, -y.
    orientations = (
        (0.0, 0.0, 0.0),
        (math.pi, 0.0, 0.0),
        (0.0, half, 0.0),
        (0.0, -half, 0.0),
        (-half, 0.0, 0.0),
        (half, 0.0, 0.0),
    )
    side = math.sqrt(FACE_AREA_M2)
    return [
        SatellitePanel((0.0, 0.0, 0.0), angles, (side, side), eta_s=0.0, eta_d=0.0, eta_a=1.0)
        for angles in orientations
    ]


@cache
def _simulated(force: str, backend: str) -> np.ndarray:
    environment = Environment(planetary_body=Earth(), ephemeris=DE421())
    geometry = SatelliteGeometry(
        mass=MASS_KG, inertia=np.diag((0.6, 0.7, 0.8)), panels=_cube()
    )
    if force == "two_body":
        forces: list = []
    elif force == "srp":
        forces = [ProjectedAreaSRPForceModel(geometry)]
    else:
        forces = [ZonalForceModel(geometry, environment, degrees=(int(force[1]),))]
    result = simulate(
        Satellite(geometry),
        environment,
        DynamicsConfig(forces=forces, torques=[]),
        State(
            AttitudeState([1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0]),
            OrbitalState.from_cartesian(POSITION, VELOCITY, EPOCH_UTC_JD),
        ),
        CoupledSolver(CoupledRK4Propagator(DT_S), tf=TF_S, progress=False),
        backend=backend,
        resultsformat=ResultsFormat(N=EVERY, satellite_position=True),
    ).satellites["sat_000"]
    np.testing.assert_allclose(result.times_s, TIMES, rtol=0.0, atol=1e-9)
    return np.asarray(result.fields["satellite_position"], dtype=np.float64)


@pytest.mark.parametrize("backend", BACKENDS)
def test_two_body_arc_uses_the_published_earth_gm(backend: str) -> None:
    error = np.linalg.norm(_simulated("two_body", backend) - _reference("two_body"), axis=1)
    # GM is quoted to 8e5 m^3/s^2 (2e-9), which moves the end of this arc by
    # 3 mm. The 1 s RK4 step leaves 6.4e-8 m (worst seen, all backends).
    assert error.max() < 1e-5


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("force", FORCES)
def test_displacement_by_one_force_matches_published_constants(
    force: str, backend: str
) -> None:
    moved = _simulated(force, backend) - _simulated("two_body", backend)
    expected = _reference(force) - _reference("two_body")
    size = np.linalg.norm(expected, axis=1)
    assert size[-1] > 0.1  # metres: every force is well above rounding
    error = np.linalg.norm(moved - expected, axis=1)
    assert np.all(error <= TOLERANCE[force] * size + FLOOR_M)


def test_tolerance_separates_the_two_gravity_models() -> None:
    """EGM96 and EGM2008 differ by more than the tolerance in every degree."""
    other = {
        2: math.sqrt(5.0) * 0.484165371736e-03,
        3: -math.sqrt(7.0) * 0.957254173792e-06,
        4: -math.sqrt(9.0) * 0.539873863789e-06,
        5: -math.sqrt(11.0) * 0.685323475630e-07,
        6: math.sqrt(13.0) * 0.149957994714e-06,
    }
    for degree, value in other.items():
        assert abs(value / ZONALS[degree] - 1.0) > 10.0 * TOLERANCE[f"J{degree}"]
