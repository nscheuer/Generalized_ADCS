"""The split (Keplerian) solver refuses orbit forces and thrust on every backend.

The split solver advances the orbit with the two-body Keplerian step, so it
cannot apply a force. ``simulate()`` must say so instead of dropping the force.
The accepted cases are checked against the closed-form circular two-body orbit
``r(t) = r0 (cos nt, sin nt cos i, sin nt sin i)`` with ``n = sqrt(mu / r0^3)``.
"""

import math

import numpy as np
import pytest

from GenADCS import (
    ADCSSubsystem,
    AttitudeSolver,
    AttitudeState,
    DE421,
    DynamicsConfig,
    Environment,
    IGRF14,
    KeplerianOrbitalPropagator,
    NRLMSISE00,
    OrbitalSolver,
    OrbitalState,
    ResultsFormat,
    RK4AttitudePropagator,
    Satellite,
    SatelliteGeometry,
    Solver,
    State,
    Thruster,
    simulate,
)
from GenADCS.backends.python.propagation import ReferenceAttitudePropagator
from GenADCS.backends.python.dynamics import (
    LunisolarForceModel,
    ProjectedAreaDragForceModel,
    ProjectedAreaDragTorqueModel,
    ProjectedAreaSRPForceModel,
    ProjectedAreaSRPTorqueModel,
    StaticGravityGradientModel,
    StaticResidualDipoleModel,
    ZonalForceModel,
)

BACKENDS = ("Python", "C", "Rust")
RADIUS_M = 6_878_137.0
INCLINATION_RAD = math.radians(51.6)
TF_S = 600.0
DT_S = 1.0


def _environment() -> Environment:
    return Environment(
        atmosphere=NRLMSISE00(), ephemeris=DE421(), magnetic_field=IGRF14()
    )


def _geometry() -> SatelliteGeometry:
    return SatelliteGeometry(mass=12.0, inertia=np.diag((0.13, 0.10, 0.05)))


def _state(environment: Environment) -> State:
    speed = math.sqrt(environment.planetary_body.gravitational_parameter / RADIUS_M)
    return State(
        AttitudeState([1.0, 0.0, 0.0, 0.0], [0.001, -0.002, 0.003]),
        OrbitalState.from_cartesian(
            [RADIUS_M, 0.0, 0.0],
            [0.0, speed * math.cos(INCLINATION_RAD), speed * math.sin(INCLINATION_RAD)],
            2_461_000.5,
        ),
    )


def _split(attitude: str) -> Solver:
    propagator = (
        RK4AttitudePropagator(DT_S)
        if attitude == "rk4"
        else ReferenceAttitudePropagator(DT_S, "nadir")
    )
    return Solver(
        orbital=OrbitalSolver(KeplerianOrbitalPropagator(DT_S)),
        attitude=AttitudeSolver(propagator),
        tf=TF_S,
        progress=False,
    )


def _thruster(enabled: bool, thrust: float = 0.5) -> Thruster:
    return Thruster(
        position=(0.0, 0.0, 0.0),
        orientation=(1.0, 0.0, 0.0),
        thrust=thrust,
        isp=220.0,
        enabled=enabled,
    )


def _circular_position(mu: float, time_s: float) -> np.ndarray:
    angle = math.sqrt(mu / RADIUS_M**3) * time_s
    return RADIUS_M * np.array(
        [
            math.cos(angle),
            math.sin(angle) * math.cos(INCLINATION_RAD),
            math.sin(angle) * math.sin(INCLINATION_RAD),
        ]
    )


def _forces(case: str, geometry: SatelliteGeometry, environment: Environment) -> list:
    return {
        "zonal": [ZonalForceModel(geometry, environment, degrees=(2,))],
        "drag": [ProjectedAreaDragForceModel(geometry)],
        "srp": [ProjectedAreaSRPForceModel(geometry)],
        "third-body": [LunisolarForceModel(geometry, environment.ephemeris)],
    }.get(case, [])


@pytest.mark.parametrize("attitude", ["rk4", "reference"])
@pytest.mark.parametrize(
    ("case", "dropped"),
    [
        ("zonal", "zonal gravity terms"),
        ("drag", "a drag force"),
        ("srp", "an SRP force"),
        ("third-body", "a third-body force"),
        ("thruster-enabled", "thruster thrust"),
        ("thruster-disabled", "thruster thrust"),
    ],
)
@pytest.mark.parametrize("backend", BACKENDS)
def test_split_solver_rejects_orbit_forces_and_thrust(
    backend: str, case: str, dropped: str, attitude: str
) -> None:
    environment = _environment()
    geometry = _geometry()
    thrusters = (
        [_thruster(enabled=case == "thruster-enabled")]
        if case.startswith("thruster")
        else []
    )
    satellite = Satellite(geometry, adcs=ADCSSubsystem(thrusters=thrusters))
    dynamics = DynamicsConfig(forces=_forces(case, geometry, environment), torques=[])
    with pytest.raises(
        ValueError, match=rf"split \(Keplerian\) solver .* cannot apply {dropped}"
    ):
        simulate(
            satellite,
            environment,
            dynamics,
            _state(environment),
            _split(attitude),
            backend=backend,
            resultsformat=ResultsFormat(satellite_position=True),
        )


@pytest.mark.parametrize("attitude", ["rk4", "reference"])
@pytest.mark.parametrize(
    "case", ["no-forces", "torques-only", "two-body-zonal", "zero-thrust"]
)
@pytest.mark.parametrize("backend", BACKENDS)
def test_split_solver_without_orbit_forces_flies_the_two_body_orbit(
    backend: str, case: str, attitude: str
) -> None:
    environment = _environment()
    geometry = _geometry()
    forces: list = []
    torques: list = []
    thrusters: list = []
    if case == "torques-only":
        torques = [
            StaticGravityGradientModel(geometry),
            ProjectedAreaDragTorqueModel(geometry),
            ProjectedAreaSRPTorqueModel(geometry),
            StaticResidualDipoleModel(np.array([0.01, -0.005, 0.008])),
        ]
    elif case == "two-body-zonal":
        forces = [ZonalForceModel(geometry, environment, degrees=())]
    elif case == "zero-thrust":
        thrusters = [_thruster(enabled=True, thrust=0.0)]
    result = simulate(
        Satellite(geometry, adcs=ADCSSubsystem(thrusters=thrusters)),
        environment,
        DynamicsConfig(forces=forces, torques=torques),
        _state(environment),
        _split(attitude),
        backend=backend,
        resultsformat=ResultsFormat(satellite_position=True),
    ).satellites["sat_000"]
    mu = environment.planetary_body.gravitational_parameter
    assert result.times_s[-1] == TF_S
    for row in (len(result.times_s) // 2, -1):
        expected = _circular_position(mu, result.times_s[row])
        # 4.5e6 m of arc; the universal-variable step is good to about 1e-9 of it.
        np.testing.assert_allclose(
            result.satellite_position[row], expected, rtol=0.0, atol=1e-4
        )
