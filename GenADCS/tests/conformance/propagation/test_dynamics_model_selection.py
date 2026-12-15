"""Model selection and requested-field rules of ``simulate()`` on every backend.

- ``dynamics.forces`` and ``dynamics.torques`` take one instance per model
  type. Constant torques and body-fixed forces are the exception: they sum.
- ``Environment.j_gravity`` without a ``ZonalForceModel`` warns, and the orbit
  is the two-body one.
- A model built from another geometry, inertia or mass is refused.
- A subclass of a built-in model is refused.
- A requested result field that cannot be recorded raises before the
  integration starts.

Expected values are closed forms computed in the tests.
"""

import math
import time
import warnings
from typing import Any

import numpy as np
import pytest

from GenADCS import (
    DE421,
    IGRF14,
    J2,
    NRLMSISE00,
    AttitudeSolver,
    AttitudeState,
    CoupledDOP853Propagator,
    CoupledRK4Propagator,
    CoupledSolver,
    DynamicsConfig,
    Environment,
    KeplerianOrbitalPropagator,
    OrbitalSolver,
    OrbitalState,
    ResultsFormat,
    RK4AttitudePropagator,
    ADCSSubsystem,
    Satellite,
    SatelliteGeometry,
    Solver,
    State,
    simulate,
    simulate_constellation,
)
from GenADCS.backends.python.dynamics import (
    ConstantTorqueModel,
    LunisolarForceModel,
    ProjectedAreaDragForceModel,
    ProjectedAreaDragTorqueModel,
    ProjectedAreaSRPForceModel,
    ProjectedAreaSRPTorqueModel,
    SentmanDragForceModel,
    SentmanDragTorqueModel,
    StaticGravityGradientModel,
    StaticResidualDipoleModel,
    ZonalForceModel,
)
from GenADCS.backends.python.hardware.ADCS_subsystem import AttitudeMEKF, AugmentedAttitudeMEKF
from GenADCS.backends.python.hardware.ADCS_subsystem.sensors import Accelerometer, Gyroscope
from GenADCS.backends.python.hardware.satellite_geometry import SatellitePanel
from GenADCS.backends.shared.simulationresult.record import check_requested_fields, record_samples

BACKENDS = ("Python", "C", "Rust")
SOLVERS = ("rk4", "dop853", "split")
EPOCH_JD = 2_461_000.5
RADIUS_M = 6_778_137.0
INCLINATION_RAD = math.radians(51.6)
ENVIRONMENT = Environment(atmosphere=NRLMSISE00(), ephemeris=DE421(), magnetic_field=IGRF14())


def _geometry(width: float = 0.1, mass: float = 4.0, inertia: Any = (0.03, 0.035, 0.02)) -> SatelliteGeometry:
    h = math.pi / 2
    faces = [((0.05, 0, 0), (0, h, 0), (width, 0.2)), ((0, 0.05, 0), (-h, 0, 0), (0.1, 0.2)),
             ((0.0, 0.3, 0.1), (0.3, 0.2, 0.1), (0.3, 0.1))]
    return SatelliteGeometry(mass=mass, inertia=np.diag(inertia),
                             panels=[SatellitePanel(p, o, d) for p, o, d in faces])


GEOMETRY = _geometry()


def _state(rate: Any = (0.01, -0.02, 0.03)) -> State:
    speed = math.sqrt(Environment().planetary_body.gravitational_parameter / RADIUS_M)
    return State(
        AttitudeState([1.0, 0.0, 0.0, 0.0], rate),
        OrbitalState.from_cartesian(
            [RADIUS_M, 0.0, 0.0],
            [0.0, speed * math.cos(INCLINATION_RAD), speed * math.sin(INCLINATION_RAD)],
            EPOCH_JD,
        ),
    )


def _solver(kind: str, tf: float = 20.0, dt: float = 1.0) -> Any:
    if kind == "dop853":
        return CoupledSolver(CoupledDOP853Propagator(dt, rtol=1e-10, atol=1e-12), tf=tf, progress=False)
    if kind == "split":
        return Solver(orbital=OrbitalSolver(KeplerianOrbitalPropagator(dt)),
                      attitude=AttitudeSolver(RK4AttitudePropagator(dt)), tf=tf, progress=False)
    return CoupledSolver(CoupledRK4Propagator(dt), tf=tf, progress=False)


def _run(backend: str, dynamics: DynamicsConfig, kind: str = "rk4", *, environment: Environment = ENVIRONMENT,
         geometry: SatelliteGeometry = GEOMETRY, state: State | None = None, tf: float = 20.0,
         resultsformat: ResultsFormat | None = None) -> Any:
    result = simulate(Satellite(geometry), environment, dynamics, state or _state(), _solver(kind, tf),
                      backend=backend, resultsformat=resultsformat)
    return result.satellites["sat_000"]


# --- one instance per model type ---------------------------------------------

DUPLICATES = {
    "ZonalForceModel": ("forces", lambda: ZonalForceModel(GEOMETRY, ENVIRONMENT)),
    "LunisolarForceModel": ("forces", lambda: LunisolarForceModel(GEOMETRY, ENVIRONMENT.ephemeris)),
    "ProjectedAreaSRPForceModel": ("forces", lambda: ProjectedAreaSRPForceModel(GEOMETRY)),
    "StaticGravityGradientModel": ("torques", lambda: StaticGravityGradientModel(GEOMETRY)),
    "ProjectedAreaSRPTorqueModel": ("torques", lambda: ProjectedAreaSRPTorqueModel(GEOMETRY)),
    "StaticResidualDipoleModel": ("torques", lambda: StaticResidualDipoleModel([0.1, 0.0, 0.0])),
}


@pytest.mark.parametrize("name", DUPLICATES)
@pytest.mark.parametrize("kind", SOLVERS)
@pytest.mark.parametrize("backend", BACKENDS)
def test_two_models_of_one_type_are_rejected(backend: str, kind: str, name: str) -> None:
    label, build = DUPLICATES[name]
    if kind == "split" and label == "forces":
        pytest.skip("the split solver takes no orbit forces")
    dynamics = DynamicsConfig(**{label: [build(), build()]})
    with pytest.raises(ValueError, match=f"dynamics.{label} may contain at most one {name}"):
        _run(backend, dynamics, kind)
    # One instance is still accepted.
    _run(backend, DynamicsConfig(**{label: [build()]}), kind, tf=2.0)


@pytest.mark.parametrize("backend", BACKENDS)
def test_two_drag_models_are_rejected_like_two_of_any_other_type(backend: str) -> None:
    with pytest.raises(ValueError, match="dynamics.forces may contain at most one drag force model"):
        _run(backend, DynamicsConfig(forces=[ProjectedAreaDragForceModel(GEOMETRY)] * 2))
    with pytest.raises(ValueError, match="dynamics.torques may contain at most one drag torque model"):
        _run(backend, DynamicsConfig(torques=[ProjectedAreaDragTorqueModel(GEOMETRY)] * 2))


@pytest.mark.parametrize("kind", SOLVERS)
@pytest.mark.parametrize("backend", BACKENDS)
def test_constant_torques_still_sum(backend: str, kind: str) -> None:
    # Spherical inertia J and zero initial rate: omega(t) = (tau_1 + tau_2) t / J.
    inertia = 0.05
    first, second = np.array([2e-5, 0.0, -1e-5]), np.array([0.0, 3e-5, 4e-5])
    sat = _run(backend, DynamicsConfig(torques=[ConstantTorqueModel(first), ConstantTorqueModel(second)]), kind,
               geometry=_geometry(inertia=(inertia,) * 3), state=_state(rate=(0.0, 0.0, 0.0)),
               resultsformat=ResultsFormat(satellite_rate=True, disturbance_torque=True))
    expected = np.outer(sat.times_s, (first + second) / inertia)
    np.testing.assert_allclose(sat.satellite_rate, expected, rtol=1e-9, atol=1e-13)
    np.testing.assert_allclose(sat.disturbance_torque, np.tile(first + second, (len(sat.times_s), 1)), rtol=1e-14)


def test_recorded_diagnostics_reject_two_models_of_one_type() -> None:
    dipoles = [StaticResidualDipoleModel([0.1, 0.0, 0.0]), StaticResidualDipoleModel([0.0, 0.1, 0.0])]
    vectors = np.array([[1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, RADIUS_M, 0.0, 0.0, 0.0, 7600.0, 0.0]])
    with pytest.raises(ValueError, match="dynamics.torques may contain at most one StaticResidualDipoleModel"):
        record_samples(np.zeros(1), vectors, ResultsFormat(magnetic_torque=True), Satellite(GEOMETRY),
                       ENVIRONMENT, DynamicsConfig(torques=dipoles), EPOCH_JD, "Python", {})


# --- Environment.j_gravity ----------------------------------------------------

def _circular_two_body(times: np.ndarray) -> np.ndarray:
    n = math.sqrt(Environment().planetary_body.gravitational_parameter / RADIUS_M**3)
    return RADIUS_M * np.column_stack((np.cos(n * times), np.sin(n * times) * math.cos(INCLINATION_RAD),
                                       np.sin(n * times) * math.sin(INCLINATION_RAD)))


@pytest.mark.parametrize("backend", BACKENDS)
def test_j_gravity_without_a_zonal_model_warns_and_stays_two_body(backend: str) -> None:
    environment = Environment(j_gravity=J2())
    fields = ResultsFormat(satellite_position=True)
    with pytest.warns(UserWarning, match="j_gravity.*ZonalForceModel"):
        alone = _run(backend, DynamicsConfig(), environment=environment, tf=600.0, resultsformat=fields)
    # Without the force model the orbit is the circular two-body one (RK4 error far below 1 m).
    assert np.abs(alone.satellite_position - _circular_two_body(alone.times_s)).max() < 1.0
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message=".*j_gravity")
        applied = _run(backend, DynamicsConfig(forces=[ZonalForceModel(GEOMETRY, environment)]),
                       environment=environment, tf=600.0, resultsformat=fields)
        _run(backend, DynamicsConfig(), environment=Environment(), tf=2.0)
        # The split solver advances a Keplerian orbit, so there is nothing to warn about.
        _run(backend, DynamicsConfig(), "split", environment=environment, tf=2.0)
    # J2 moves the satellite by more than 100 m in 600 s.
    assert np.abs(applied.satellite_position - _circular_two_body(applied.times_s)).max() > 100.0


# --- model geometry against the satellite --------------------------------------

OTHER = _geometry(width=0.2, mass=9.0, inertia=(0.06, 0.07, 0.04))
MISMATCHES = {
    "drag_force": ("forces", lambda g: ProjectedAreaDragForceModel(g), "drag_force_model geometry differs from satellite.geometry"),
    "drag_torque": ("torques", lambda g: ProjectedAreaDragTorqueModel(g), "drag_torque_model geometry differs from satellite.geometry"),
    "sentman_force": ("forces", lambda g: SentmanDragForceModel(g), "drag_force_model geometry differs from satellite.geometry"),
    "sentman_torque": ("torques", lambda g: SentmanDragTorqueModel(g), "drag_torque_model geometry differs from satellite.geometry"),
    "srp_force": ("forces", lambda g: ProjectedAreaSRPForceModel(g), "srp_force_model geometry differs from satellite.geometry"),
    "srp_torque": ("torques", lambda g: ProjectedAreaSRPTorqueModel(g), "srp_torque_model geometry differs from satellite.geometry"),
    "gravity_gradient": ("torques", lambda g: StaticGravityGradientModel(g), "gravity_gradient_model inertia differs from satellite.geometry"),
    "third_body": ("forces", lambda g: LunisolarForceModel(g, ENVIRONMENT.ephemeris), "third_body_model mass or ephemeris differs from the simulation configuration"),
}


@pytest.mark.parametrize("case", MISMATCHES)
@pytest.mark.parametrize("kind", ("rk4", "split"))
@pytest.mark.parametrize("backend", BACKENDS)
def test_model_built_from_another_geometry_is_rejected(backend: str, kind: str, case: str) -> None:
    label, build, message = MISMATCHES[case]
    if kind == "split" and label == "forces":
        pytest.skip("the split solver takes no orbit forces")
    with pytest.raises(ValueError, match=message):
        _run(backend, DynamicsConfig(**{label: [build(OTHER)]}), kind)
    # A model built from an equal copy of the satellite geometry is accepted.
    _run(backend, DynamicsConfig(**{label: [build(_geometry())]}), kind, tf=2.0)


@pytest.mark.parametrize("backend", BACKENDS)
def test_changed_panel_coefficient_is_rejected(backend: str) -> None:
    # Same panel shapes, different drag coefficient: the drag model no longer matches.
    geometry = _geometry()
    model = ProjectedAreaDragTorqueModel(geometry)
    changed = _geometry()
    changed.panels = [SatellitePanel(p.position, p.orientation, p.dimensions, cd=3.0) for p in changed.panels]
    with pytest.raises(ValueError, match="drag_torque_model geometry differs from satellite.geometry"):
        _run(backend, DynamicsConfig(torques=[model]), geometry=changed)


# --- subclasses of the built-in models -----------------------------------------

class _GravityGradientPlusConstant(StaticGravityGradientModel):
    """A user model whose extra torque the compiled kernels cannot apply."""

    def evaluate(self, *args: Any, **kwargs: Any) -> np.ndarray:
        return super().evaluate(*args, **kwargs) + np.array([1e-3, 0.0, 0.0])


class _RenamedZonal(ZonalForceModel):
    pass


@pytest.mark.parametrize("kind", SOLVERS)
@pytest.mark.parametrize("backend", BACKENDS)
def test_subclass_of_a_builtin_torque_model_is_rejected(backend: str, kind: str) -> None:
    with pytest.raises(TypeError, match="unsupported"):
        _run(backend, DynamicsConfig(torques=[_GravityGradientPlusConstant(GEOMETRY)]), kind)


@pytest.mark.parametrize("backend", BACKENDS)
def test_subclass_of_a_builtin_force_model_is_rejected(backend: str) -> None:
    with pytest.raises(TypeError, match="unsupported"):
        _run(backend, DynamicsConfig(forces=[_RenamedZonal(GEOMETRY, ENVIRONMENT)]))


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("kind", ("force", "torque"))
def test_subclass_reusing_builtin_name_is_rejected(backend: str, kind: str) -> None:
    # The native dispatch uses names across backends. A subclass with the same
    # name would run built-in physics but record the overridden evaluate().
    if kind == "force":
        model = type("ZonalForceModel", (_RenamedZonal,), {})
        dynamics = DynamicsConfig(forces=[model(GEOMETRY, ENVIRONMENT)])
    else:
        model = type("StaticGravityGradientModel", (_GravityGradientPlusConstant,), {})
        dynamics = DynamicsConfig(torques=[model(GEOMETRY)])
    with pytest.raises(TypeError, match="unsupported"):
        _run(backend, dynamics, tf=1.0)


# --- requested fields are checked before the integration ------------------------

MISSING = {
    "magnetic_field": "magnetic_field requires an environment magnetic model",
    "relative_sun_vector": "Sun diagnostics require an ephemeris",
    "eclipse_state": "Sun diagnostics require an ephemeris",
    "atmospheric_density": "atmospheric diagnostics require an atmosphere",
    "relative_atmospheric_velocity": "atmospheric diagnostics require an atmosphere",
    "kalman_gain": "kalman_gain requires an estimator",
    "expected_reading_missing": "expected_reading_missing requires an estimator",
    "estimated_position": "estimated_position requires an estimator",
    "estimated_inertia": "estimated_inertia requires an augmented estimator with estimate_inertia=True",
    "obc_mode": "obc_mode requires an OBCSubsystem with a state_machine",
    "adcs_mode": "adcs_mode requires an ADCS or OBC state_machine",
    "adcs_goal": "adcs_goal requires an ADCS or OBC state_machine",
}
# Ten million one-second steps take from half a minute (Rust) to several
# minutes (Python) to integrate; the check must answer long before that.
LONG_TF_S = 1.0e7
FAIL_FAST_S = 10.0


@pytest.mark.parametrize("field", MISSING)
@pytest.mark.parametrize("kind", ("rk4", "split"))
@pytest.mark.parametrize("backend", BACKENDS)
def test_unavailable_field_raises_before_integrating(backend: str, kind: str, field: str) -> None:
    resultsformat = ResultsFormat(N=1_000_000, **{field: True})
    start = time.perf_counter()
    with pytest.raises(ValueError, match=MISSING[field]):
        _run(backend, DynamicsConfig(), kind, environment=Environment(), tf=LONG_TF_S,
             resultsformat=resultsformat)
    assert time.perf_counter() - start < FAIL_FAST_S


def test_core_estimate_fields_without_an_estimator_are_accepted() -> None:
    """They record NaN, so only the other estimate diagnostics need an estimator on their own."""
    satellite = Satellite(GEOMETRY)
    check_requested_fields(ResultsFormat(estimated_attitude=True, kalman_gain=True), satellite, Environment(),
                           DynamicsConfig())
    with pytest.raises(ValueError, match="kalman_gain requires an estimator"):
        check_requested_fields(ResultsFormat(kalman_gain=True), satellite, Environment(), DynamicsConfig())
    with pytest.raises(ValueError, match="estimated_inertia requires an augmented estimator"):
        check_requested_fields(ResultsFormat(estimated_attitude=True, estimated_inertia=True), satellite,
                               Environment(), DynamicsConfig())


@pytest.mark.parametrize("field", ("estimated_inertia", "estimated_residual_dipole", "estimated_external_torque",
                                   "estimated_sensor_biases"))
@pytest.mark.parametrize("backend", BACKENDS)
def test_plain_estimator_cannot_record_an_augmented_block(backend: str, field: str) -> None:
    estimator = AttitudeMEKF(np.array([1.0, 0.0, 0.0, 0.0]), np.zeros(3), np.eye(6) * 1e-4, 1e-8)
    satellite = Satellite(GEOMETRY, adcs=ADCSSubsystem(N=1, estimator=estimator))
    start = time.perf_counter()
    with pytest.raises(ValueError, match=f"{field} requires an augmented estimator"):
        simulate(satellite, ENVIRONMENT, DynamicsConfig(), _state(), _solver("rk4", LONG_TF_S),
                 backend=backend, resultsformat=ResultsFormat(N=1_000_000, **{field: True}))
    assert time.perf_counter() - start < FAIL_FAST_S


@pytest.mark.parametrize("backend", BACKENDS)
def test_duplicate_models_raise_before_integrating(backend: str) -> None:
    dipoles = [StaticResidualDipoleModel([0.1, 0.0, 0.0]), StaticResidualDipoleModel([0.0, 0.1, 0.0])]
    start = time.perf_counter()
    with pytest.raises(ValueError, match="at most one StaticResidualDipoleModel"):
        _run(backend, DynamicsConfig(torques=dipoles), tf=LONG_TF_S,
             resultsformat=ResultsFormat(N=1_000_000, magnetic_torque=True))
    assert time.perf_counter() - start < FAIL_FAST_S


def _bias_satellite(sensor_type: Any, estimate_bias: bool, record: bool = False) -> Satellite:
    q = np.array([1.0, 0.0, 0.0, 0.0])
    sensor = sensor_type(np.zeros(3), q, q, 10.0, np.eye(3) * 1e-6, np.zeros(3), estimate_bias=estimate_bias)
    width = 9 if sensor_type is Gyroscope and estimate_bias else 6
    estimator = AugmentedAttitudeMEKF(q, np.zeros(3), np.eye(width) * 1e-4, 1e-8,
                                      record=("estimated_sensor_biases",) if record else ())
    return Satellite(GEOMETRY, adcs=ADCSSubsystem(sensors=[sensor], estimator=estimator))


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("sensor_type,record", [(Gyroscope, False), (Accelerometer, True)])
def test_augmented_estimator_requires_a_bias_state(backend: str, sensor_type: Any, record: bool) -> None:
    # Accelerometer accepts estimate_bias, but adds no attitude filter states.
    sat = _bias_satellite(sensor_type, sensor_type is Accelerometer, record)
    with pytest.raises(ValueError, match="estimated_sensor_biases.*estimate_bias=True"):
        simulate(sat, ENVIRONMENT, DynamicsConfig(), _state(), _solver("rk4", 1.0), backend=backend,
                 resultsformat=ResultsFormat(estimated_sensor_biases=not record))


@pytest.mark.parametrize("backend", BACKENDS)
def test_constellation_biases_require_at_least_one_state_across_members(backend: str) -> None:
    fmt = ResultsFormat(estimated_sensor_biases=True)
    sats = [_bias_satellite(Gyroscope, False), _bias_satellite(Gyroscope, False)]
    with pytest.raises(ValueError, match="estimated_sensor_biases.*estimate_bias=True"):
        simulate_constellation(sats, ENVIRONMENT, DynamicsConfig(), [_state(), _state()], _solver("rk4", 1.0),
                               backend=backend, resultsformat=fmt)
    sats[1] = _bias_satellite(Gyroscope, True)
    result = simulate_constellation(sats, ENVIRONMENT, DynamicsConfig(), [_state(), _state()], _solver("rk4", 1.0),
                                    backend=backend, resultsformat=fmt)
    assert result.satellites["sat_000"].fields["estimated_sensor_biases"].shape == (2, 0)
    assert result.satellites["sat_001"].fields["estimated_sensor_biases"].shape == (2, 3)


@pytest.mark.parametrize("backend", BACKENDS)
def test_constellation_biases_identify_an_incompatible_member(backend: str) -> None:
    plain = AttitudeMEKF(np.array([1.0, 0.0, 0.0, 0.0]), np.zeros(3), np.eye(6) * 1e-4, 1e-8)
    sats = [_bias_satellite(Gyroscope, True, record=True), Satellite(GEOMETRY, adcs=ADCSSubsystem(estimator=plain))]
    with pytest.raises(ValueError, match="estimated_sensor_biases.*sat_001"):
        simulate_constellation(sats, ENVIRONMENT, DynamicsConfig(), [_state(), _state()], _solver("rk4", 1.0),
                               backend=backend)
