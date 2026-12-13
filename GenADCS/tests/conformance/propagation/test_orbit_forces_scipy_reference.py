"""Orbits flown with the force models against an independent scipy integration.

``simulate()`` runs on every backend with the coupled RK4 and DOP853
propagators and three force sets: none (two-body), J2, and J2 with the Sun and
Moon. The reference is ``scipy.integrate.solve_ivp`` (DOP853, rtol 1e-13) on a
right-hand side written here in NumPy:

* two-body: ``-mu r / |r|^3``;
* J2: ``-(3/2) J2 mu R^2 / |r|^5 * (x (1 - 5 z^2/|r|^2), y (1 - 5 z^2/|r|^2),
  z (3 - 5 z^2/|r|^2))``;
* Sun and Moon: ``sum_k GM_k ((s_k - r) / |s_k - r|^3 - s_k / |s_k|^3)`` with
  positions from jplephem 2.24 reading DE421, tabulated below.

``mu`` and ``R`` are the WGS84 defining values, and ``J2 = sqrt(5) *
0.484165371736e-3`` is the unnormalized EGM96 degree-2 zonal (Lemoine et al.,
NASA/TP-1998-206861). GenADCS pairs the EGM96 J2 with the WGS84 radius, and
so does this reference. The solar GM is from DE405. For the lunar GM we
use the same input as the Python force model passed to all three runs.
The propagation check can then run on either side of the DE421 correction.
The separate physical-constants tests check the published value.

Drag is not included: an independent right-hand side would need its own
NRLMSISE-00, and the density itself is checked against the NRL Fortran model
in ``tests/conformance/environment/atmosphere``.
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
from GenADCS.backends.python.dynamics import LunisolarForceModel, ZonalForceModel
from GenADCS.backends.python.dynamics.third_body_model.lunisolar import MOON_MU_M3_S2

BACKENDS = ("Python", "C", "Rust")
SOLVERS = ("rk4", "dop853")
CASES = ("two_body", "j2", "j2_lunisolar")
EPOCH_UTC_JD = 2_461_000.5
TF_S = 3600.0
DT_S = 2.0
EVERY = 450  # rows at 0, 900, ..., 3600 s

EARTH_GM = 3.986004418e14  # m^3/s^2, WGS84
EARTH_RADIUS = 6378137.0  # m, WGS84
J2 = math.sqrt(5.0) * 0.484165371736e-3  # EGM96
SUN_GM = 1.32712440018e20  # m^3/s^2
LEGACY_MOON_GM = 4.9048695e12
DE421_MOON_GM = 4.902800076e12  # Folkner, Williams and Boggs (2009), Table 1

# (seconds after the epoch, Sun [m], Moon [m]): geocentric ICRF positions from
# jplephem 2.24 on de421.bsp at TDB = UTC + 69.184 s + (0.001657 sin g +
# 0.000014 sin 2g) s, g = 357.53 deg + 0.98560028 deg (JD_TT - 2451545.0).
# Sun = [0,10] - [0,3] - [3,399]; Moon = [3,301] - [3,399].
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

# case: (position [m], velocity [m/s]). Two-body: the 2 s RK4 step leaves
# 2e-5 m and 1.4e-8 m/s. With J2 the limit is the coefficient, not the
# integrator: EGM96 gives C20 a formal sigma of 3.6e-11 (7e-8 of its value),
# which is 3.6 mm on the 49 km that J2 moves this orbit in the hour, so the
# tolerance sits below that. Worst seen 1.6e-4 m and 1.4e-7 m/s, the same on
# both solvers: GenADCS stores J2 to nine digits (1.08262668e-3), 3.3e-9
# below the value used here.
TOLERANCES = {
    "two_body": (1e-4, 1e-7),
    "j2": (1e-3, 1e-6),
    "j2_lunisolar": (1e-3, 1e-6),
}

# A 500 km by 1500 km orbit inclined 51.6 deg, started at perigee on +x.
PERIGEE_RADIUS = EARTH_RADIUS + 500e3
SEMI_MAJOR_AXIS = EARTH_RADIUS + 1000e3
INCLINATION = math.radians(51.6)


def _initial() -> tuple[np.ndarray, np.ndarray]:
    speed = math.sqrt(EARTH_GM * (2.0 / PERIGEE_RADIUS - 1.0 / SEMI_MAJOR_AXIS))
    return (
        np.array([PERIGEE_RADIUS, 0.0, 0.0]),
        speed * np.array([0.0, math.cos(INCLINATION), math.sin(INCLINATION)]),
    )


def _interpolate(table: np.ndarray, time_s: float) -> np.ndarray:
    """Quartic through the five tabulated positions (sub-millimetre error)."""
    weights = np.ones(5)
    for j in range(5):
        for k in range(5):
            if j != k:
                weights[j] *= (time_s - _NODES[k]) / (_NODES[j] - _NODES[k])
    return weights @ table


def _acceleration(case: str, time_s: float, position: np.ndarray) -> np.ndarray:
    x, y, z = position
    r = float(np.linalg.norm(position))
    acceleration = -EARTH_GM * position / r**3
    if case in ("j2", "j2_lunisolar"):
        ratio = 5.0 * z * z / (r * r)
        acceleration = acceleration - 1.5 * J2 * EARTH_GM * EARTH_RADIUS**2 / r**5 * np.array(
            [x * (1.0 - ratio), y * (1.0 - ratio), z * (3.0 - ratio)]
        )
    if case == "j2_lunisolar":
        for table, gm in ((_SUN, SUN_GM), (_MOON, MOON_MU_M3_S2)):
            body = _interpolate(table, time_s)
            offset = body - position
            acceleration = acceleration + gm * (
                offset / np.linalg.norm(offset) ** 3 - body / np.linalg.norm(body) ** 3
            )
    return acceleration


@cache
def _reference(case: str) -> np.ndarray:
    """Rows of position and velocity at the table times."""
    solution = solve_ivp(
        lambda t, y: np.concatenate((y[3:], _acceleration(case, t, y[:3]))),
        (0.0, TF_S),
        np.concatenate(_initial()),
        method="DOP853",
        t_eval=_NODES,
        rtol=1e-13,
        atol=1e-9,
    )
    assert solution.success
    return solution.y.T


@cache
def _simulated(case: str, solver: str, backend: str) -> np.ndarray:
    environment = Environment(ephemeris=DE421())
    geometry = SatelliteGeometry(mass=12.0, inertia=np.diag((0.13, 0.10, 0.05)))
    forces: list = []
    if case in ("j2", "j2_lunisolar"):
        forces.append(ZonalForceModel(geometry, environment, degrees=(2,)))
    if case == "j2_lunisolar":
        forces.append(LunisolarForceModel(geometry, environment.ephemeris))
    position, velocity = _initial()
    # DOP853 is adaptive with a default rtol of 1e-9; hold it to the grid.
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
            N=EVERY, satellite_position=True, satellite_velocity=True
        ),
    ).satellites["sat_000"]
    np.testing.assert_allclose(result.times_s, _NODES, rtol=0.0, atol=1e-9)
    return np.hstack(
        (result.fields["satellite_position"], result.fields["satellite_velocity"])
    )


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("solver", SOLVERS)
@pytest.mark.parametrize("case", CASES)
def test_orbit_matches_scipy_reference(case: str, solver: str, backend: str) -> None:
    simulated = _simulated(case, solver, backend)
    reference = _reference(case)
    position_error = np.linalg.norm(simulated[:, :3] - reference[:, :3], axis=1)
    velocity_error = np.linalg.norm(simulated[:, 3:] - reference[:, 3:], axis=1)
    position_tolerance, velocity_tolerance = TOLERANCES[case]
    assert position_error.max() < position_tolerance
    assert velocity_error.max() < velocity_tolerance


def test_lunar_gm_matches_a_known_model_value() -> None:
    assert MOON_MU_M3_S2 in (LEGACY_MOON_GM, DE421_MOON_GM)


def test_each_force_moves_the_reference_orbit_far_more_than_the_tolerance() -> None:
    """J2 moves the orbit by kilometres and the Sun and Moon by metres."""
    two_body, j2, both = (_reference(case)[-1, :3] for case in CASES)
    assert np.linalg.norm(j2 - two_body) > 1e3
    assert np.linalg.norm(both - j2) > 1.0
