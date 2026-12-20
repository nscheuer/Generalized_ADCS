"""The split (Keplerian) solver refuses orbit forces and thrust on every backend.

The split solver advances the orbit with the two-body Keplerian step, so it
cannot apply a force. ``simulate()`` must say so instead of dropping the force.
The accepted cases are checked against the closed-form circular two-body orbit
``r(t) = r0 (cos nt, sin nt cos i, sin nt sin i)`` with ``n = sqrt(mu / r0^3)``.

``Solver(ignore_thruster_force=True)`` accepts thrusters: their torque acts on
the attitude, their net force is not applied to the orbit, and ``simulate()``
warns once.
"""

import importlib
import math
import warnings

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
from GenADCS.backends.shared.split_solver import ThrusterForceIgnoredWarning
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


def _split(attitude: str, tf: float = TF_S, **options) -> Solver:
    propagator = (
        RK4AttitudePropagator(DT_S)
        if attitude == "rk4"
        else ReferenceAttitudePropagator(DT_S, "nadir")
    )
    return Solver(
        orbital=OrbitalSolver(KeplerianOrbitalPropagator(DT_S)),
        attitude=AttitudeSolver(propagator),
        tf=tf,
        progress=False,
        **options,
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
    ) as error:
        simulate(
            satellite,
            environment,
            dynamics,
            _state(environment),
            _split(attitude),
            backend=backend,
            resultsformat=ResultsFormat(satellite_position=True),
        )
    message = str(error.value)
    assert "use a CoupledSolver" in message
    # Only thrusters have an opt-in; force models are rejected by presence.
    assert ("Solver(ignore_thruster_force=True)" in message) == case.startswith(
        "thruster"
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


# Thruster opt-in. A thruster at arm r with thrust F along axis a applies the
# body torque r x (F a) about the centre of mass. Starting at rest, a torque
# along a principal axis gives omega(dt) = I^-1 tau dt exactly (omega x I omega
# stays zero), which the RK4 step reproduces to rounding.
THRUST_N = 0.01
ARM_M = 0.1
INERTIA_DIAG = np.array([0.13, 0.10, 0.05])


def _offset_thrusters(case: str) -> list[Thruster]:
    # +x thrust at +y arm: tau = (0, ARM, 0) x (F, 0, 0) = (0, 0, -ARM F).
    plus = Thruster(
        position=(0.0, ARM_M, 0.0),
        orientation=(1.0, 0.0, 0.0),
        thrust=THRUST_N,
        isp=220.0,
        enabled=True,
    )
    # -x thrust at -y arm: (0, -ARM, 0) x (-F, 0, 0) = (0, 0, -ARM F) as well,
    # and the two forces cancel.
    minus = Thruster(
        position=(0.0, -ARM_M, 0.0),
        orientation=(-1.0, 0.0, 0.0),
        thrust=THRUST_N,
        isp=220.0,
        enabled=True,
    )
    return {"single": [plus], "couple": [plus, minus], "none": []}[case]


def _one_step(backend: str, thrusters: list[Thruster], solver) -> dict:
    environment = _environment()
    state = State(
        AttitudeState([1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0]),
        _state(environment).orbit,
    )
    result = simulate(
        Satellite(
            SatelliteGeometry(mass=12.0, inertia=np.diag(INERTIA_DIAG)),
            adcs=ADCSSubsystem(thrusters=thrusters),
        ),
        environment,
        DynamicsConfig(forces=[], torques=[]),
        state,
        solver,
        backend=backend,
        resultsformat=ResultsFormat(satellite_position=True, satellite_velocity=True),
    ).satellites["sat_000"]
    return {
        "rate": np.asarray(result.satellite_rate[-1]),
        "position": np.asarray(result.satellite_position[-1]),
        "velocity": np.asarray(result.satellite_velocity[-1]),
        "time": result.times_s[-1],
    }


@pytest.mark.parametrize(("case", "arms"), [("single", 1.0), ("couple", 2.0)])
@pytest.mark.parametrize("backend", BACKENDS)
def test_split_solver_opt_in_applies_thruster_torque_not_force(
    backend: str, case: str, arms: float
) -> None:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        run = _one_step(
            backend,
            _offset_thrusters(case),
            _split("rk4", tf=DT_S, ignore_thruster_force=True),
        )
    ignored = [w for w in caught if issubclass(w.category, ThrusterForceIgnoredWarning)]
    assert len(ignored) == 1, [str(w.message) for w in caught]
    assert "ignores the thrusters' net force" in str(ignored[0].message)
    assert run["time"] == DT_S
    # Hand-computed: the couple doubles the single thruster's torque.
    expected_rate = np.array([0.0, 0.0, -arms * ARM_M * THRUST_N / INERTIA_DIAG[2] * DT_S])
    np.testing.assert_allclose(run["rate"], expected_rate, rtol=1e-12, atol=1e-15)
    # The orbit is the thruster-free two-body orbit, to the bit.
    free = _one_step(backend, [], _split("rk4", tf=DT_S))
    np.testing.assert_array_equal(run["position"], free["position"])
    np.testing.assert_array_equal(run["velocity"], free["velocity"])


@pytest.mark.parametrize("backend", BACKENDS)
def test_split_solver_opt_in_torque_matches_the_coupled_solver(backend: str) -> None:
    # The coupled solver applies the same thruster torque, and the balanced
    # couple's forces cancel there: its orbit matches the thruster-free one.
    from GenADCS import CoupledRK4Propagator, CoupledSolver

    def coupled():
        return CoupledSolver(CoupledRK4Propagator(DT_S), tf=DT_S, progress=False)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ThrusterForceIgnoredWarning)
        split = _one_step(
            backend,
            _offset_thrusters("couple"),
            _split("rk4", tf=DT_S, ignore_thruster_force=True),
        )
    full = _one_step(backend, _offset_thrusters("couple"), coupled())
    free = _one_step(backend, [], coupled())
    np.testing.assert_allclose(split["rate"], full["rate"], rtol=1e-12, atol=1e-15)
    np.testing.assert_allclose(full["position"], free["position"], rtol=0.0, atol=1e-9)
    np.testing.assert_allclose(full["velocity"], free["velocity"], rtol=0.0, atol=1e-12)


@pytest.mark.parametrize("backend", BACKENDS)
def test_split_solver_opt_in_still_rejects_force_models(backend: str) -> None:
    environment = _environment()
    geometry = _geometry()
    with warnings.catch_warnings(), pytest.raises(
        ValueError, match="cannot apply a drag force"
    ):
        warnings.simplefilter("ignore", ThrusterForceIgnoredWarning)
        simulate(
            Satellite(geometry, adcs=ADCSSubsystem(thrusters=_offset_thrusters("single"))),
            environment,
            DynamicsConfig(forces=_forces("drag", geometry, environment), torques=[]),
            _state(environment),
            _split("rk4", ignore_thruster_force=True),
            backend=backend,
        )


@pytest.mark.parametrize("backend", BACKENDS)
def test_split_solver_opt_in_without_thrust_does_not_warn(backend: str) -> None:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        _one_step(backend, [], _split("rk4", tf=DT_S, ignore_thruster_force=True))
    assert not [w for w in caught if issubclass(w.category, ThrusterForceIgnoredWarning)]


@pytest.mark.parametrize("package", ["python", "cpp", "rust"])
def test_backend_solver_ignore_thruster_force_option(package: str) -> None:
    solver_module = importlib.import_module(f"GenADCS.backends.{package}.solver")
    from GenADCS import CoupledRK4Propagator, CoupledSolver

    def split(**options):
        return solver_module.Solver(
            orbital=OrbitalSolver(KeplerianOrbitalPropagator(DT_S)),
            attitude=AttitudeSolver(RK4AttitudePropagator(DT_S)),
            tf=DT_S,
            progress=False,
            **options,
        )

    assert split().ignore_thruster_force is False
    assert split(ignore_thruster_force=True).ignore_thruster_force is True
    with pytest.raises(ValueError, match="applies to the split solver only"):
        solver_module.Solver(
            coupled=CoupledSolver(CoupledRK4Propagator(DT_S), tf=DT_S),
            ignore_thruster_force=True,
        )


@pytest.mark.parametrize("backend", ["C", "Rust"])
def test_native_solver_opt_in_reaches_the_native_split_solver(backend: str) -> None:
    # The backend's own Solver class carries the opt-in into its native loop.
    package = {"C": "cpp", "Rust": "rust"}[backend]
    solver_module = importlib.import_module(f"GenADCS.backends.{package}.solver")
    solver = solver_module.Solver(
        orbital=OrbitalSolver(KeplerianOrbitalPropagator(DT_S)),
        attitude=AttitudeSolver(RK4AttitudePropagator(DT_S)),
        tf=DT_S,
        progress=False,
        ignore_thruster_force=True,
    )
    with pytest.warns(ThrusterForceIgnoredWarning):
        run = _one_step(backend, _offset_thrusters("single"), solver)
    expected_rate = np.array([0.0, 0.0, -ARM_M * THRUST_N / INERTIA_DIAG[2] * DT_S])
    np.testing.assert_allclose(run["rate"], expected_rate, rtol=1e-12, atol=1e-15)
