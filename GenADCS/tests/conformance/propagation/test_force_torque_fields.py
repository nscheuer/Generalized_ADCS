"""Recorded force and torque fields on every backend, against closed forms.

Every expected value is a numpy formula evaluated here at the recorded states,
never another backend's output and never the model code under test:

* two-body gravity ``-mu m r / r^3`` and the J2 term of the zonal potential;
* point-mass third bodies with the indirect term (Sun and Moon positions are
  environment data, read from DE421);
* flat-plate drag ``-1/2 rho |v| A C_d (n.v^) v`` and flat-plate solar radiation
  pressure, summed over the panels, with torques ``sum arm x F``. The recorded
  density, Sun vector and illumination are inputs of these laws;
* gravity gradient ``3 mu / r^5 r_b x (J r_b)`` and dipole torque ``m x B``;
* thruster force ``thrust * axis`` and torque ``arm x F``, magnetorquer torque
  ``(sum axis_i m_i) x B`` and wheel torque ``sum axis_i u_i`` for the
  commanded values;
* Newton's and Euler's equations by finite differences of the trajectory.

Forces are inertial [N]; torques are body-frame [N m] about the centre of
mass. ``q`` is the scalar-first quaternion body<-inertial.
"""

from typing import Any

import numpy as np
import pytest

from GenADCS import OnboardInputs
from GenADCS import (
    Accelerometer,
    ADCSSubsystem,
    AttitudeSolver,
    AttitudeState,
    CoupledDOP853Propagator,
    CoupledRK4Propagator,
    CoupledSolver,
    DE421,
    DynamicsConfig,
    Earth,
    Environment,
    KeplerianOrbitalPropagator,
    Magnetorquer,
    OrbitalSolver,
    OrbitalState,
    ReactionWheel,
    ResultsFormat,
    RK4AttitudePropagator,
    Satellite,
    SatelliteGeometry,
    Solver,
    State,
    Thruster,
    simulate,
    simulate_constellation,
)
from GenADCS.backends.python.dynamics import (
    BodyFixedForceModel,
    ConstantTorqueModel,
    LunisolarForceModel,
    ProjectedAreaDragForceModel,
    ProjectedAreaDragTorqueModel,
    ProjectedAreaSRPForceModel,
    ProjectedAreaSRPTorqueModel,
    StaticGravityGradientModel,
    StaticResidualDipoleModel,
    ZonalForceModel,
)
from GenADCS.backends.python.environment import IGRF14, SMADAtmosphere
from GenADCS.backends.python.environment.ephemeris import BODY_MOON
from GenADCS.backends.python.hardware import (
    ADCSMode,
    ADCSStateMachine,
    AttitudeController,
    BDot,
    L2Allocator,
    MRPFeedbackLinearized,
    Mode,
    OBCStateMachine,
    OBCSubsystem,
    SatellitePanel,
    Telecommand,
    Transition,
)
from GenADCS.backends.python.hardware.ADCS_subsystem.goals import VelocityGoal
from GenADCS.backends.python.hardware.ADCS_subsystem.sensors import Gyroscope, Magnetometer
from GenADCS.backends.python.helpers.math.time.conversions import utc_jd_to_tdb_jd
from GenADCS.backends.python.state import WheelMomentumState
from GenADCS.backends.shared.split_solver import ThrusterForceIgnoredWarning

BACKENDS = ("Python", "C", "Rust")
COUPLED = ("coupled_rk4", "coupled_dop853")
MU = 3.986004415e14  # IERS Conventions (2010), TT-compatible GM, also the EGM2008 GM
RADIUS = 6_378_137.0
ZONAL_RADIUS = 6_378_136.3  # m, EGM2008 zonal reference radius
J2 = 1.082626173852222e-3  # tide-free, EGM2008
SUN_MU = 1.32712440018e20
MOON_MU = 4.902800076e12  # DE421, Folkner, Williams and Boggs (2009), Table 1
AU = 149_597_870_700.0
SOLAR_PRESSURE = 1361.0 / 299_792_458.0
EARTH_RATE = 7.2921150e-5
EPOCH = 2_461_000.5
MASS = 10.0
INERTIA = np.array([[0.13, 0.01, -0.005], [0.01, 0.10, 0.003], [-0.005, 0.003, 0.12]])
IDENTITY = np.array([1.0, 0.0, 0.0, 0.0])
# Panel normals are the local +Z axis turned by (roll, pitch, yaw).
PANELS = (
    dict(position=(0.02, 0.0, 0.15), orientation=(0.0, 0.0, 0.0), dimensions=(0.2, 0.3),
         eta_s=0.3, eta_d=0.2, eta_a=0.5, cd=2.2, normal=(0.0, 0.0, 1.0)),
    dict(position=(0.15, 0.03, 0.0), orientation=(0.0, np.pi / 2, 0.0), dimensions=(0.1, 0.3),
         eta_s=0.1, eta_d=0.6, eta_a=0.3, cd=2.4, normal=(1.0, 0.0, 0.0)),
    dict(position=(0.0, -0.15, 0.01), orientation=(np.pi / 2, 0.0, 0.0), dimensions=(0.2, 0.1),
         eta_s=0.0, eta_d=0.0, eta_a=1.0, cd=2.0, normal=(0.0, -1.0, 0.0)),
)
DIPOLE = np.array([0.05, -0.02, 0.03])
CONSTANT_TORQUE = np.array([2e-6, -1e-6, 3e-6])
LEAK_FORCE = np.array([2e-4, 1e-4, -3e-4])
LEAK_POINT = np.array([0.05, -0.02, 0.1])
# One thruster off the centre of mass: (position, direction, thrust, bias).
THRUSTER = (np.array([0.0, 0.1, 0.05]), np.array([0.6, 0.0, 0.8]), 1.2e-3, -0.2e-3)
# Parts of environmental_force: the perturbing forces, without two-body central gravity.
PERTURBING_FORCE_PARTS = ("J2_force", "J3_force", "J4_force", "J5_force", "J6_force", "lunisolar_force",
                          "aerodynamic_force", "solar_radiation_force", "body_fixed_force")
FORCE_PARTS = ("gravity_force", *PERTURBING_FORCE_PARTS)
TORQUE_PARTS = ("gravity_gradient_torque", "aerodynamic_torque", "solar_radiation_torque", "magnetic_torque",
                "disturbance_torque", "body_fixed_torque")
AOCS_TORQUE_PARTS = ("thruster_torque", "magnetorquer_torque", "reaction_wheel_torque")
ALL_FIELDS = (*FORCE_PARTS, *TORQUE_PARTS, *AOCS_TORQUE_PARTS, "thruster_force", "environmental_force",
              "AOCS_force", "total_force", "environmental_torque", "AOCS_torque", "total_torque",
              "satellite_position", "satellite_velocity", "relative_sun_vector", "eclipse_state",
              "atmospheric_density", "magnetic_field")


def _dcm(q: np.ndarray) -> np.ndarray:
    """Inertial-to-body DCM of a scalar-first quaternion q_body<-inertial."""
    q = q / np.linalg.norm(q)
    w, v = q[0], q[1:]
    skew = np.array([[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]])
    return (w * w - v @ v) * np.eye(3) + 2.0 * np.outer(v, v) + 2.0 * w * skew


def _solver(kind: str, dt: float, tf: float, **options: Any) -> Any:
    if kind == "coupled_rk4":
        return CoupledSolver(CoupledRK4Propagator(dt), tf=tf, progress=False)
    if kind == "coupled_dop853":
        return CoupledSolver(CoupledDOP853Propagator(dt, rtol=1e-12, atol=1e-14), tf=tf, progress=False)
    return Solver(orbital=OrbitalSolver(KeplerianOrbitalPropagator(dt)),
                  attitude=AttitudeSolver(RK4AttitudePropagator(dt)), tf=tf, progress=False, **options)


def _orbit() -> OrbitalState:
    r0 = RADIUS + 400e3
    speed = np.sqrt(MU / r0)
    # On the sunlit side at this epoch (the Sun is near right ascension 237 deg, declination -20 deg).
    return OrbitalState.from_cartesian((-0.6 * r0, -0.64 * r0, -0.48 * r0),
                                       (0.8 * speed, -0.48 * speed, -0.36 * speed), EPOCH)


def _geometry(panels: bool = True) -> SatelliteGeometry:
    keys = ("position", "orientation", "dimensions", "eta_s", "eta_d", "eta_a", "cd")
    return SatelliteGeometry(MASS, INERTIA, [SatellitePanel(**{k: p[k] for k in keys}) for p in PANELS] if panels else [])


def _thruster(**options: Any) -> Thruster:
    position, direction, thrust, bias = THRUSTER
    return Thruster(tuple(position), tuple(direction), thrust=thrust, isp=220.0, bias=bias, **options)


def _fields(result: Any) -> dict:
    sat = next(iter(result.satellites.values()))
    return {"t": sat.times_s, **sat.fields}


def _gyro() -> Gyroscope:
    return Gyroscope(np.zeros(3), IDENTITY, IDENTITY, 10.0, 1e-30 * np.eye(3), np.zeros(3))


def _magnetometer() -> Magnetometer:
    return Magnetometer(np.zeros(3), IDENTITY, IDENTITY, 1.0, 1e-30 * np.eye(3), np.zeros(3))


def _environment_run(backend: str, kind: str, dt: float = 0.5, tf: float = 10.0) -> dict:
    """Every environment model and one always-on thruster, tumbling in a 400 km orbit."""
    geometry = _geometry()
    environment = Environment(planetary_body=Earth(), magnetic_field=IGRF14(), atmosphere=SMADAtmosphere(),
                              ephemeris=DE421())
    dynamics = DynamicsConfig(
        forces=[ZonalForceModel(geometry, environment, degrees=(2,)),
                LunisolarForceModel(geometry, environment.ephemeris),
                ProjectedAreaDragForceModel(geometry), ProjectedAreaSRPForceModel(geometry),
                BodyFixedForceModel(LEAK_FORCE, LEAK_POINT)],
        torques=[StaticGravityGradientModel(geometry), StaticResidualDipoleModel(DIPOLE),
                 ProjectedAreaDragTorqueModel(geometry), ProjectedAreaSRPTorqueModel(geometry),
                 ConstantTorqueModel(CONSTANT_TORQUE)],
    )
    satellite = Satellite(geometry, ADCSSubsystem(thrusters=[_thruster()], N=1))
    state = State(AttitudeState((0.9, 0.1, -0.3, 0.2), (0.02, -0.03, 0.01)), _orbit())
    result = simulate(satellite, environment, dynamics, state, _solver(kind, dt, tf), backend=backend,
                      resultsformat=ResultsFormat(N=1, **{name: True for name in ALL_FIELDS}))
    return _fields(result)


def _panel_forces_b(direction_b: np.ndarray, law: Any) -> tuple[np.ndarray, np.ndarray]:
    """Force and torque in body axes of a per-panel law ``law(panel, cosine)``."""
    force, torque = np.zeros(3), np.zeros(3)
    for panel in PANELS:
        normal = np.asarray(panel["normal"])
        cosine = normal @ direction_b
        if cosine > 0.0:
            area = panel["dimensions"][0] * panel["dimensions"][1]
            panel_force = law(panel, normal, area, cosine)
            force += panel_force
            torque += np.cross(np.asarray(panel["position"]), panel_force)
    return force, torque


@pytest.mark.parametrize("kind", COUPLED)
@pytest.mark.parametrize("backend", BACKENDS)
def test_each_environment_field_matches_its_closed_form(backend: str, kind: str) -> None:
    out = _environment_run(backend, kind)
    ephemeris = DE421()
    for k, t in enumerate(out["t"]):
        r, v, q = out["satellite_position"][k], out["satellite_velocity"][k], out["satellite_attitude"][k]
        dcm = _dcm(q)
        radius = np.linalg.norm(r)
        np.testing.assert_allclose(out["gravity_force"][k], -MU * MASS * r / radius**3, rtol=1e-13)
        # J2 potential gradient about the inertial z axis (Vallado 2013, eq. 8-25).
        z2 = (r[2] / radius) ** 2
        j2 = -1.5 * J2 * MU * ZONAL_RADIUS**2 / radius**5 * r * np.array([1 - 5 * z2, 1 - 5 * z2, 3 - 5 * z2])
        np.testing.assert_allclose(out["J2_force"][k], MASS * j2, rtol=1e-9)
        for name in ("J3_force", "J4_force", "J5_force", "J6_force"):
            np.testing.assert_array_equal(out[name][k], 0.0)
        # Third bodies as point masses, with the acceleration of the Earth-centred origin.
        sun = out["relative_sun_vector"][k] + r
        moon = 1000.0 * np.asarray(ephemeris.position(BODY_MOON, utc_jd_to_tdb_jd(EPOCH + t / 86400.0)))
        third = sum(mu * ((body - r) / np.linalg.norm(body - r) ** 3 - body / np.linalg.norm(body) ** 3)
                    for body, mu in ((sun, SUN_MU), (moon, MOON_MU)))
        np.testing.assert_allclose(out["lunisolar_force"][k], MASS * third, rtol=1e-9)
        # Flat-plate drag in an atmosphere turning with the Earth.
        flow_b = dcm @ (v - np.cross([0.0, 0.0, EARTH_RATE], r))
        speed = np.linalg.norm(flow_b)
        density = out["atmospheric_density"][k, 0]
        assert density > 0.0
        drag, drag_torque = _panel_forces_b(
            flow_b / speed, lambda p, n, area, c: -0.5 * density * speed * area * p["cd"] * c * flow_b)
        np.testing.assert_allclose(out["aerodynamic_force"][k], dcm.T @ drag, rtol=1e-9, atol=1e-18)
        np.testing.assert_allclose(out["aerodynamic_torque"][k], drag_torque, rtol=1e-9, atol=1e-19)
        # Flat-plate radiation pressure: absorbed + diffuse along the Sun line,
        # specular and diffuse recoil along the normal (Montenbruck & Gill 2000, eq. 3.73).
        to_sun = out["relative_sun_vector"][k]
        sun_b = dcm @ (to_sun / np.linalg.norm(to_sun))
        pressure = SOLAR_PRESSURE * (AU / np.linalg.norm(to_sun)) ** 2 * out["eclipse_state"][k, 0]
        assert pressure > 0.0
        srp, srp_torque = _panel_forces_b(
            sun_b, lambda p, n, area, c: -pressure * area * c * (
                (p["eta_a"] + p["eta_d"]) * sun_b + (2 * p["eta_s"] * c + 2 / 3 * p["eta_d"]) * n))
        np.testing.assert_allclose(out["solar_radiation_force"][k], dcm.T @ srp, rtol=1e-9, atol=1e-20)
        np.testing.assert_allclose(out["solar_radiation_torque"][k], srp_torque, rtol=1e-9, atol=1e-21)
        np.testing.assert_allclose(out["body_fixed_force"][k], dcm.T @ LEAK_FORCE, rtol=1e-12)
        np.testing.assert_allclose(out["body_fixed_torque"][k], np.cross(LEAK_POINT, LEAK_FORCE), rtol=1e-12)
        r_b = dcm @ r
        np.testing.assert_allclose(out["gravity_gradient_torque"][k],
                                   3 * MU / radius**5 * np.cross(r_b, INERTIA @ r_b), rtol=1e-9, atol=1e-20)
        np.testing.assert_allclose(out["magnetic_torque"][k], np.cross(DIPOLE, dcm @ out["magnetic_field"][k]),
                                   rtol=1e-9, atol=1e-20)
        np.testing.assert_array_equal(out["disturbance_torque"][k], CONSTANT_TORQUE)
    # Each model contributes: no field is zero by omission.
    for name in ("J2_force", "lunisolar_force", "aerodynamic_force", "solar_radiation_force", *TORQUE_PARTS):
        assert np.all(np.linalg.norm(out[name], axis=1) > 0.0), name


@pytest.mark.parametrize("kind", COUPLED)
@pytest.mark.parametrize("backend", BACKENDS)
def test_aggregates_are_the_sums_of_their_parts(backend: str, kind: str) -> None:
    out = _environment_run(backend, kind)
    np.testing.assert_allclose(out["environmental_force"], sum(out[name] for name in PERTURBING_FORCE_PARTS),
                               rtol=1e-14)
    np.testing.assert_allclose(out["environmental_torque"], sum(out[name] for name in TORQUE_PARTS),
                               rtol=1e-12, atol=1e-22)
    np.testing.assert_array_equal(out["AOCS_force"], out["thruster_force"])
    np.testing.assert_allclose(out["AOCS_torque"], sum(out[name] for name in AOCS_TORQUE_PARTS), rtol=1e-14)
    np.testing.assert_array_equal(out["total_force"],
                                  out["gravity_force"] + out["environmental_force"] + out["AOCS_force"])
    np.testing.assert_array_equal(out["total_torque"], out["environmental_torque"] + out["AOCS_torque"])
    # Central gravity exerts no torque: gravity gradient is a disturbance and stays in the environment sum.
    assert np.all(np.linalg.norm(out["gravity_gradient_torque"], axis=1) > 0.0)
    without = sum(out[name] for name in TORQUE_PARTS if name != "gravity_gradient_torque")
    np.testing.assert_allclose(out["environmental_torque"] - without, out["gravity_gradient_torque"],
                               rtol=1e-9, atol=1e-22)


@pytest.mark.parametrize("kind", COUPLED)
@pytest.mark.parametrize("backend", BACKENDS)
def test_environmental_force_excludes_central_gravity(backend: str, kind: str) -> None:
    """With J2 and third bodies only, ``environmental_force`` is their hand-computed sum.

    Two-body gravity is about 87 N on this 10 kg satellite and the perturbing
    forces about 0.1 N, so a sum that held gravity could not pass.
    """
    geometry = _geometry(False)
    environment = Environment(planetary_body=Earth(), ephemeris=DE421())
    dynamics = DynamicsConfig(forces=[ZonalForceModel(geometry, environment, degrees=(2,)),
                                      LunisolarForceModel(geometry, environment.ephemeris)])
    satellite = Satellite(geometry, ADCSSubsystem(thrusters=[_thruster()], N=1))
    state = State(AttitudeState((0.9, 0.1, -0.3, 0.2), (0.02, -0.03, 0.01)), _orbit())
    names = ("environmental_force", "gravity_force", "AOCS_force", "total_force", "satellite_position",
             "relative_sun_vector")
    out = _fields(simulate(satellite, environment, dynamics, state, _solver(kind, 0.5, 10.0), backend=backend,
                           resultsformat=ResultsFormat(N=1, **{name: True for name in names})))
    ephemeris = DE421()
    expected = np.empty_like(out["environmental_force"])
    for k, t in enumerate(out["t"]):
        r = out["satellite_position"][k]
        radius = np.linalg.norm(r)
        z2 = (r[2] / radius) ** 2
        j2 = -1.5 * J2 * MU * ZONAL_RADIUS**2 / radius**5 * r * np.array([1 - 5 * z2, 1 - 5 * z2, 3 - 5 * z2])
        sun = out["relative_sun_vector"][k] + r
        moon = 1000.0 * np.asarray(ephemeris.position(BODY_MOON, utc_jd_to_tdb_jd(EPOCH + t / 86400.0)))
        third = sum(mu * ((body - r) / np.linalg.norm(body - r) ** 3 - body / np.linalg.norm(body) ** 3)
                    for body, mu in ((sun, SUN_MU), (moon, MOON_MU)))
        expected[k] = MASS * (j2 + third)
    np.testing.assert_allclose(out["environmental_force"], expected, rtol=1e-9)
    magnitude = np.linalg.norm(out["environmental_force"], axis=1)
    np.testing.assert_allclose(magnitude, np.linalg.norm(expected, axis=1), rtol=1e-9)
    gravity = np.linalg.norm(out["gravity_force"], axis=1)
    assert np.all(gravity > 80.0) and np.all(magnitude < 0.5) and np.all(magnitude > 0.01)
    # The subtraction loses the digits gravity takes: 87 N in doubles leaves about 1e-14 N.
    np.testing.assert_allclose(out["total_force"] - out["gravity_force"] - out["AOCS_force"],
                               out["environmental_force"], rtol=0, atol=1e-13)
    assert np.all(np.linalg.norm(out["AOCS_force"], axis=1) > 0.0)


@pytest.mark.parametrize("backend", BACKENDS)
def test_environmental_force_alone_does_not_record_gravity(backend: str) -> None:
    satellite = Satellite(_geometry(False), ADCSSubsystem(N=1))
    state = State(AttitudeState(IDENTITY, (0.0, 0.0, 0.0)), _orbit())
    result = simulate(satellite, Environment(planetary_body=Earth()), DynamicsConfig(), state,
                      _solver("coupled_rk4", 1.0, 3.0), backend=backend,
                      resultsformat=ResultsFormat(N=1, environmental_force=True))
    out = _fields(result)
    # Two-body motion has no perturbing force, and gravity is neither added nor returned.
    np.testing.assert_array_equal(out["environmental_force"], 0.0)
    assert "gravity_force" not in out and "total_force" not in out


@pytest.mark.parametrize("kind", COUPLED)
@pytest.mark.parametrize("backend", BACKENDS)
def test_thruster_fields_match_thrust_times_axis(backend: str, kind: str) -> None:
    out = _environment_run(backend, kind)
    position, direction, thrust, bias = THRUSTER
    force_b = (thrust + bias) * direction / np.linalg.norm(direction)
    for k in range(out["t"].size):
        np.testing.assert_allclose(out["thruster_force"][k], _dcm(out["satellite_attitude"][k]).T @ force_b,
                                   rtol=1e-12)
    np.testing.assert_allclose(out["thruster_torque"], np.tile(np.cross(position, force_b), (out["t"].size, 1)),
                               rtol=1e-12, atol=1e-20)
    np.testing.assert_array_equal(out["magnetorquer_torque"], 0.0)
    np.testing.assert_array_equal(out["reaction_wheel_torque"], 0.0)


@pytest.mark.parametrize("kind", COUPLED)
@pytest.mark.parametrize("backend", BACKENDS)
def test_trajectory_obeys_newton_and_euler_with_the_total_fields(backend: str, kind: str) -> None:
    """Central differences of the recorded velocity and rate give the totals.

    ``total_force`` includes two-body gravity, so ``total_force / mass`` is the
    whole acceleration. The truncation error is ``dt^2 / 6`` times the third
    derivative: about 5e-7 m/s^2 and 1e-9 N m here.
    """
    dt = 0.5
    out = _environment_run(backend, kind, dt=dt)
    inner = slice(1, -1)
    acceleration = (out["satellite_velocity"][2:] - out["satellite_velocity"][:-2]) / (2 * dt)
    np.testing.assert_allclose(acceleration, out["total_force"][inner] / MASS, rtol=0, atol=2e-6)
    rate = out["satellite_rate"]
    rate_dot = (rate[2:] - rate[:-2]) / (2 * dt)
    euler = rate_dot @ INERTIA.T + np.cross(rate[inner], rate[inner] @ INERTIA.T)
    np.testing.assert_allclose(euler, out["total_torque"][inner], rtol=0, atol=2e-8)
    # The actuators matter at this tolerance: the environment alone does not close the balance.
    thrust = THRUSTER[2] + THRUSTER[3]
    environment = out["gravity_force"][inner] + out["environmental_force"][inner]
    assert np.all(np.linalg.norm(acceleration - environment / MASS, axis=1) > 0.9 * thrust / MASS)
    assert np.all(np.linalg.norm(euler - out["environmental_torque"][inner], axis=1) > 5e-5)


def _bdot_run(backend: str, kind: str, n_steps: int = 20, dt: float = 0.5, **options: Any) -> dict:
    mtqs = [Magnetorquer((0.0, 0.0, 0.0), axis, 0.5) for axis in ((1.0, 0.0, 0.0), (0.0, 2.0, 0.0), (0.6, 0.0, 0.8))]
    satellite = Satellite(_geometry(False), ADCSSubsystem(sensors=[_magnetometer()], magnetorquers=mtqs,
                                                          controller=BDot(1e4), N=1))
    state = State(AttitudeState((0.98, 0.1, -0.1, 0.1), (0.03, -0.02, 0.04)), _orbit())
    names = ("magnetorquer_torque", "AOCS_torque", "total_torque", "environmental_torque", "magnetic_field",
             "gravity_gradient_torque", *options.pop("extra", ()))
    result = simulate(
        satellite, Environment(planetary_body=Earth(), magnetic_field=IGRF14()),
        DynamicsConfig(torques=[StaticGravityGradientModel(satellite.geometry)]), state,
        _solver(kind, dt, n_steps * dt), backend=backend,
        resultsformat=ResultsFormat(N=1, **{name: True for name in names}, **options))
    return _fields(result)


MTQ_AXES = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.6, 0.0, 0.8]])


@pytest.mark.parametrize("kind", (*COUPLED, "split"))
@pytest.mark.parametrize("backend", BACKENDS)
def test_magnetorquer_torque_is_commanded_dipole_cross_field(backend: str, kind: str) -> None:
    dt = 0.5
    out = _bdot_run(backend, kind, dt=dt, commanded_magnetic_dipole=True)
    commands = out["commanded_magnetic_dipole"]
    assert np.all(np.linalg.norm(commands[1:], axis=1) > 1e-3)
    field_b = np.array([_dcm(q) @ b for q, b in zip(out["satellite_attitude"], out["magnetic_field"])])
    expected = np.cross(commands @ MTQ_AXES, field_b)
    np.testing.assert_allclose(out["magnetorquer_torque"], expected, rtol=1e-9, atol=1e-20)
    np.testing.assert_array_equal(out["AOCS_torque"], out["magnetorquer_torque"])
    np.testing.assert_array_equal(out["environmental_torque"], out["gravity_gradient_torque"])
    np.testing.assert_array_equal(out["total_torque"], out["environmental_torque"] + out["AOCS_torque"])
    # The command of row k is held over the step that starts there: Euler's
    # equation over each step, with the dipole of row k and the mean of the
    # end-point fields and gyroscopic terms (trapezoid error ~ dt^2).
    rate = out["satellite_rate"]
    momentum = rate @ INERTIA.T
    gyroscopic = np.cross(rate, momentum)
    held = 0.5 * (np.cross(commands[:-1] @ MTQ_AXES, field_b[:-1]) + np.cross(commands[:-1] @ MTQ_AXES, field_b[1:]))
    gradient = out["gravity_gradient_torque"]
    balance = (np.diff(momentum, axis=0) / dt + 0.5 * (gyroscopic[:-1] + gyroscopic[1:])
               - 0.5 * (gradient[:-1] + gradient[1:]))
    scale = np.linalg.norm(held, axis=1).max()
    np.testing.assert_allclose(balance[1:], held[1:], rtol=0, atol=2e-3 * scale)
    # A one-step shift of the commands would not close it.
    shifted = 0.5 * (np.cross(commands[1:] @ MTQ_AXES, field_b[:-1]) + np.cross(commands[1:] @ MTQ_AXES, field_b[1:]))
    assert np.abs(balance[1:-1] - shifted[1:-1]).max() > 20 * np.abs(balance[1:] - held[1:]).max()


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("kind", (*COUPLED, "split"))
@pytest.mark.parametrize("devices", [False, True])
def test_passive_control_histories(backend: str, kind: str, devices: bool) -> None:
    """A passive satellite can still have sensors, actuators and a firing thruster."""
    from contextlib import nullcontext

    origin = (0.0, 0.0, 0.0)
    axis = (0.0, 0.0, 1.0)
    adcs = ADCSSubsystem(
        N=4,
        sensors=[_gyro()] if devices else [],
        reaction_wheels=[ReactionWheel(origin, axis, 0.001, 0.04, 0.5)] if devices else [],
        magnetorquers=[Magnetorquer(origin, axis, 0.5)] if devices else [],
        thrusters=[_thruster(), _thruster(enabled=False)],
    )
    initial = State(
        AttitudeState(IDENTITY, np.zeros(3)),
        _orbit(),
        WheelMomentumState(wheel_momentum=np.zeros(int(devices))),
    )
    fmt = ResultsFormat(
        N=2,
        goal_attitude=True,
        goal_rate=True,
        feedforward_attitude=True,
        feedforward_rate=True,
        feedforward_torque=True,
        reference_torque=True,
        commanded_wheel_torque=True,
        commanded_magnetic_dipole=True,
        thruster_enabled=True,
    )
    opts = {"ignore_thruster_force": True} if kind == "split" else {}
    with pytest.warns(ThrusterForceIgnoredWarning) if kind == "split" else nullcontext():
        result = simulate(
            Satellite(_geometry(False), adcs),
            Environment(magnetic_field=IGRF14()),
            DynamicsConfig(),
            initial,
            _solver(kind, 0.25, 1.0, **opts),
            backend=backend,
            resultsformat=fmt,
        )
    member = result.satellites["sat_000"]
    out = member.fields
    np.testing.assert_array_equal(member.times_s, [0.0, 0.5, 1.0])
    for name in ("goal_attitude", "feedforward_attitude"):
        np.testing.assert_array_equal(out[name], np.full((3, 4), np.nan))
    for name in ("goal_rate", "feedforward_rate", "feedforward_torque", "reference_torque"):
        np.testing.assert_array_equal(out[name], np.full((3, 3), np.nan))
    for name in ("commanded_wheel_torque", "commanded_magnetic_dipole"):
        np.testing.assert_array_equal(out[name], np.zeros((3, int(devices))))
    np.testing.assert_array_equal(out["thruster_enabled"], np.tile([1.0, 0.0], (3, 1)))


@pytest.mark.parametrize("state_machine", [False, True])
def test_missing_control_log_still_raises_for_active_satellite(state_machine: bool) -> None:
    from GenADCS.backends.shared.simulationresult.record import record_samples

    if state_machine:
        adcs = ADCSSubsystem(
            state_machine=ADCSStateMachine(initial="idle", modes=[ADCSMode("idle")])
        )
    else:
        adcs = ADCSSubsystem(controller=BDot(1e4))
    with pytest.raises(ValueError, match="reference_torque was requested"):
        record_samples(
            [0.0],
            np.zeros((1, 13)),
            ResultsFormat(reference_torque=True),
            Satellite(_geometry(False), adcs),
            Environment(),
            DynamicsConfig(),
            EPOCH,
            "Python",
        )


@pytest.mark.parametrize("backend", BACKENDS)
def test_actuator_logs_are_returned_only_when_requested(backend: str) -> None:
    out = _bdot_run(backend, "coupled_rk4", n_steps=4)
    assert "commanded_magnetic_dipole" not in out
    assert np.all(np.linalg.norm(out["AOCS_torque"][1:], axis=1) > 0.0)


WHEEL_AXES = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.6, 0.0, 0.8]])
WHEEL_INERTIA = 1e-4


def _wheel_case(limit: float, momentum) -> tuple[Satellite, State]:
    wheels = [ReactionWheel((0.0, 0.0, 0.0), tuple(axis), WHEEL_INERTIA, 0.02, limit) for axis in WHEEL_AXES]
    controller = AttitudeController(feedback=MRPFeedbackLinearized(kp=np.diag((0.05,) * 3), kd=np.diag((0.08,) * 3)),
                                    allocator=L2Allocator())
    satellite = Satellite(_geometry(False), ADCSSubsystem(sensors=[_gyro()], reaction_wheels=wheels,
                                                          controller=controller, N=1))
    state = State(AttitudeState((0.98, 0.1, -0.1, 0.1), (0.03, -0.02, 0.04)), _orbit(),
                  WheelMomentumState(wheel_momentum=np.asarray(momentum, dtype=float)))
    return satellite, state


def _wheel_run(backend: str, kind: str, *, limit: float = 0.5, momentum=(0.0, 0.0, 0.0), dt: float = 0.5,
               n_steps: int = 20) -> dict:
    satellite, state = _wheel_case(limit, momentum)
    result = simulate(
        satellite,
        Environment(planetary_body=Earth()),
        DynamicsConfig(),
        state,
        _solver(kind, dt, n_steps * dt),
        backend=backend,
        resultsformat=ResultsFormat(
            N=1,
            reaction_wheel_torque=True,
            AOCS_torque=True,
            total_torque=True,
            environmental_torque=True,
            commanded_wheel_torque=True,
        ),
        onboard_inputs=OnboardInputs(
            attitude="ideal", angular_rate="ideal", wheel_momentum="ideal"
        ),
    )
    return _fields(result)


@pytest.mark.parametrize("kind", (*COUPLED, "split"))
@pytest.mark.parametrize("backend", BACKENDS)
def test_wheel_torque_is_the_commanded_motor_torque_on_the_body(backend: str, kind: str) -> None:
    dt = 0.5
    out = _wheel_run(backend, kind, dt=dt)
    commands = out["commanded_wheel_torque"]
    assert np.all(np.linalg.norm(commands, axis=1) > 1e-4)
    np.testing.assert_allclose(out["reaction_wheel_torque"], commands @ WHEEL_AXES, rtol=1e-13)
    np.testing.assert_array_equal(out["AOCS_torque"], out["reaction_wheel_torque"])
    np.testing.assert_array_equal(out["environmental_torque"], 0.0)
    np.testing.assert_array_equal(out["total_torque"], out["AOCS_torque"])
    # Row k's command is held over the step that starts there. Each rotor obeys
    # d/dt (h + I_w a.w) = -u exactly, so the change over a step is -u_k dt.
    rotor = out["satellite_wheel_momenta"] + WHEEL_INERTIA * out["satellite_rate"] @ WHEEL_AXES.T
    np.testing.assert_allclose(np.diff(rotor, axis=0) / dt, -commands[:-1], rtol=1e-9, atol=1e-12)
    # Euler's equation with the wheels: d/dt (J w) = total_torque - w x (J w + sum a h),
    # to the trapezoid error of the gyroscopic term.
    rate = out["satellite_rate"]
    momentum = rate @ INERTIA.T
    gyroscopic = np.cross(rate, momentum + out["satellite_wheel_momenta"] @ WHEEL_AXES)
    bus_momentum = momentum - WHEEL_INERTIA * (rate @ WHEEL_AXES.T) @ WHEEL_AXES
    balance = np.diff(bus_momentum, axis=0) / dt + 0.5 * (gyroscopic[:-1] + gyroscopic[1:])
    np.testing.assert_allclose(balance, out["total_torque"][:-1], rtol=0, atol=1e-6)


@pytest.mark.parametrize("backend", BACKENDS)
def test_a_wheel_held_at_its_momentum_limit_applies_no_torque(backend: str) -> None:
    """Wheels start at -limit and +limit: whichever is pushed outward is held."""
    limit = 0.02
    out = _wheel_run(backend, "coupled_rk4", limit=limit, momentum=(-limit, limit, 0.0), n_steps=6)
    commands = out["commanded_wheel_torque"]
    momenta = out["satellite_wheel_momenta"]
    expected = np.zeros_like(out["reaction_wheel_torque"])
    held_rows = 0
    for k in range(out["t"].size):
        # hdot = -u - I_w a.wdot: a wheel at its limit with -u pointing outward
        # stays there (the rotor term is 1e-4 of u here and cannot change the sign).
        held = (np.abs(momenta[k]) >= limit) & (-commands[k] * np.sign(momenta[k]) > 1e-6)
        held_rows += int(held.any())
        expected[k] = (commands[k] * ~held) @ WHEEL_AXES
    assert held_rows >= 3
    np.testing.assert_allclose(out["reaction_wheel_torque"], expected, rtol=1e-13, atol=1e-20)


def _burn_run(backend: str, kind: str, dt: float = 1.0, **options: Any) -> dict:
    """A thruster along body +z, off until a telecommand at 3 s and on until 7 s."""
    thruster = Thruster((0.0, 0.0, 0.0), (0.0, 0.0, 1.0), thrust=0.5, isp=220.0, enabled=False, name="main")
    wheels = [ReactionWheel((0.0, 0.0, 0.0), tuple(axis), WHEEL_INERTIA, 0.02, 0.5) for axis in np.eye(3)]
    # Weak gains: the body barely turns within a step, so the thrust direction is nearly constant over it.
    controller = AttitudeController(feedback=MRPFeedbackLinearized(kp=1e-4, kd=1e-3), allocator=L2Allocator())
    adcs_sm = ADCSStateMachine(modes=[ADCSMode("PROGRADE", goal=VelocityGoal(), controller=controller)],
                               initial="PROGRADE")
    obc_sm = OBCStateMachine(
        modes=[Mode("COAST", bindings={"adcs": "PROGRADE", "actuators": {"main": False}}),
               Mode("BURN", bindings={"adcs": "PROGRADE", "actuators": {"main": True}})],
        initial="COAST",
        transitions=[Transition("COAST", "BURN", trigger=Telecommand("START", actuators={"main": True})),
                     Transition("BURN", "COAST", trigger=Telecommand("END", actuators={"main": False}))],
        timeline=[(3.0, "START"), (7.0, "END")],
    )
    satellite = Satellite(_geometry(False), ADCSSubsystem(reaction_wheels=wheels, thrusters=[thruster],
                                                          state_machine=adcs_sm, N=1),
                          obc=OBCSubsystem(state_machine=obc_sm, N=1))
    state = State(AttitudeState(IDENTITY, (0.0, 0.0, 0.0)), _orbit(), WheelMomentumState(wheel_momentum=np.zeros(3)))
    result = simulate(
        satellite,
        Environment(planetary_body=Earth(), ephemeris=DE421()),
        DynamicsConfig(),
        state,
        _solver(kind, dt, 10.0),
        backend=backend,
        resultsformat=ResultsFormat(
            N=1,
            satellite_position=True,
            satellite_velocity=True,
            thruster_force=True,
            AOCS_force=True,
            total_force=True,
            gravity_force=True,
            **options,
        ),
        onboard_inputs=OnboardInputs(
            attitude="ideal", angular_rate="ideal", orbit="ideal", wheel_momentum="ideal"
        ),
    )
    return _fields(result)


@pytest.mark.parametrize("kind", COUPLED)
@pytest.mark.parametrize("backend", BACKENDS)
def test_thruster_force_follows_the_state_machine(backend: str, kind: str) -> None:
    dt = 1.0
    out = _burn_run(backend, kind, dt=dt, thruster_enabled=True)
    t = out["t"]
    firing = out["thruster_enabled"][:, 0]
    assert set(np.unique(firing)) == {0.0, 1.0} and 3 <= firing.sum() <= 5
    axis_i = np.array([_dcm(q).T @ [0.0, 0.0, 1.0] for q in out["satellite_attitude"]])
    np.testing.assert_allclose(out["thruster_force"], 0.5 * firing[:, None] * axis_i, rtol=1e-12, atol=1e-20)
    np.testing.assert_array_equal(out["AOCS_force"], out["thruster_force"])
    np.testing.assert_array_equal(out["total_force"], out["gravity_force"] + out["thruster_force"])
    # The flag of row k acts over the step that starts there: the velocity
    # change over each step, less gravity (trapezoid), is the thrust of row k.
    gravity = out["gravity_force"] / MASS
    kick = np.diff(out["satellite_velocity"], axis=0) / dt - 0.5 * (gravity[:-1] + gravity[1:])
    mean_axis = 0.5 * (axis_i[:-1] + axis_i[1:])
    np.testing.assert_allclose(kick, firing[:-1, None] * 0.5 / MASS * mean_axis, rtol=0, atol=2e-5)
    assert t.size == 11


@pytest.mark.parametrize("backend", BACKENDS)
def test_thruster_log_is_dropped_unless_requested_and_static_without_a_state_machine(backend: str) -> None:
    assert "thruster_enabled" not in _burn_run(backend, "coupled_rk4")
    satellite = Satellite(_geometry(False), ADCSSubsystem(thrusters=[_thruster(), _thruster(enabled=False)], N=1))
    state = State(AttitudeState(IDENTITY, (0.0, 0.0, 0.0)), _orbit())
    result = simulate(satellite, Environment(planetary_body=Earth()), DynamicsConfig(), state,
                      _solver("coupled_rk4", 1.0, 3.0), backend=backend,
                      resultsformat=ResultsFormat(N=1, thruster_enabled=True, thruster_force=True))
    out = _fields(result)
    np.testing.assert_array_equal(out["thruster_enabled"], np.tile([1.0, 0.0], (4, 1)))
    position, direction, thrust, bias = THRUSTER
    # The disabled thruster adds nothing; the enabled one is off-centre, so the body turns.
    expected = np.array([_dcm(q).T @ ((thrust + bias) * direction) for q in out["satellite_attitude"]])
    np.testing.assert_allclose(out["thruster_force"], expected, rtol=1e-12)
    assert np.abs(out["satellite_rate"][-1]).max() > 0.0


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("extra", [None, "goal_attitude", "thruster_enabled"])
def test_split_initial_mode_enables_thruster_before_first_record(backend: str, extra: str | None) -> None:
    """The first row must describe the burn even without a goal or actuator log."""
    machine = ADCSStateMachine(modes=[ADCSMode("ON", actuators={"main": True})], initial="ON")
    adcs = ADCSSubsystem(state_machine=machine, thrusters=[_thruster(enabled=False, name="main")], N=1)
    state = State(AttitudeState(IDENTITY, (0.0, 0.0, 0.0)), _orbit())
    with pytest.warns(ThrusterForceIgnoredWarning):
        result = simulate(
            Satellite(_geometry(False), adcs), Environment(planetary_body=Earth()), DynamicsConfig(), state,
            _solver("split", 0.1, 0.2, ignore_thruster_force=True), backend=backend,
            resultsformat=ResultsFormat(N=1, total_torque=True, goal_attitude=extra == "goal_attitude",
                                        thruster_enabled=extra == "thruster_enabled"))
    out = _fields(result)
    position, direction, thrust, bias = THRUSTER
    torque = np.cross(position, (thrust + bias) * direction)
    np.testing.assert_allclose(out["total_torque"], np.tile(torque, (3, 1)), rtol=1e-12)
    assert np.linalg.norm(out["satellite_rate"][1]) > 0.0
    if extra == "thruster_enabled":
        np.testing.assert_array_equal(out["thruster_enabled"], np.ones((3, 1)))
    else:
        assert "thruster_enabled" not in out


@pytest.mark.parametrize("backend", BACKENDS)
def test_split_solver_reports_the_thruster_torque_and_no_thruster_force(backend: str) -> None:
    """With ``ignore_thruster_force=True`` the thrust turns the body and leaves the orbit alone."""
    dt = 0.5
    sensor = Accelerometer(np.zeros(3), IDENTITY, IDENTITY, 1.0, 1e-30 * np.eye(3), np.zeros(3))
    satellite = Satellite(
        _geometry(False), ADCSSubsystem(thrusters=[_thruster()], sensors=[sensor], N=1)
    )
    state = State(AttitudeState((0.9, 0.1, -0.3, 0.2), (0.02, -0.03, 0.01)), _orbit())
    names = (
        "thruster_force",
        "thruster_torque",
        "AOCS_force",
        "AOCS_torque",
        "total_force",
        "total_torque",
        "gravity_force",
        "environmental_force",
        "gravity_gradient_torque",
        "satellite_position",
        "satellite_velocity",
        "accelerometer_clean",
    )
    with pytest.warns(UserWarning):
        result = simulate(satellite, Environment(planetary_body=Earth()),
                          DynamicsConfig(torques=[StaticGravityGradientModel(satellite.geometry)]), state,
                          _solver("split", dt, 10.0, ignore_thruster_force=True), backend=backend,
                          resultsformat=ResultsFormat(N=1, **{name: True for name in names}))
    out = _fields(result)
    position, direction, thrust, bias = THRUSTER
    force_b = (thrust + bias) * direction
    acceleration = result.satellites["sat_000"].accelerometer_clean
    assert acceleration is not None
    np.testing.assert_allclose(acceleration, 0.0, rtol=0, atol=1e-13)
    np.testing.assert_array_equal(out["thruster_force"], 0.0)
    np.testing.assert_array_equal(out["AOCS_force"], 0.0)
    r = out["satellite_position"]
    central = -MU * MASS * r / np.linalg.norm(r, axis=1, keepdims=True) ** 3
    np.testing.assert_allclose(out["total_force"], central, rtol=1e-13)
    np.testing.assert_array_equal(out["environmental_force"], 0.0)
    np.testing.assert_allclose(out["thruster_torque"], np.tile(np.cross(position, force_b), (r.shape[0], 1)),
                               rtol=1e-12, atol=1e-20)
    np.testing.assert_array_equal(out["total_torque"], out["gravity_gradient_torque"] + out["thruster_torque"])
    # The Keplerian orbit feels gravity only; the attitude feels the thruster torque.
    inner = slice(1, -1)
    acceleration = (out["satellite_velocity"][2:] - out["satellite_velocity"][:-2]) / (2 * dt)
    np.testing.assert_allclose(acceleration, out["total_force"][inner] / MASS, rtol=0, atol=2e-6)
    rate = out["satellite_rate"]
    euler = (rate[2:] - rate[:-2]) / (2 * dt) @ INERTIA.T + np.cross(rate[inner], rate[inner] @ INERTIA.T)
    np.testing.assert_allclose(euler, out["total_torque"][inner], rtol=0, atol=2e-8)


@pytest.mark.parametrize("backend", BACKENDS)
def test_magnetorquer_torque_without_a_magnetic_model_raises_before_integrating(backend: str) -> None:
    mtqs = [Magnetorquer((0.0, 0.0, 0.0), tuple(axis), 0.5) for axis in np.eye(3)]
    satellite = Satellite(_geometry(False), ADCSSubsystem(sensors=[_magnetometer()], magnetorquers=mtqs,
                                                          controller=BDot(1e4), N=1))
    state = State(AttitudeState(IDENTITY, (0.01, 0.0, 0.0)), _orbit())
    # A year of 0.1 s steps: this returns at once only if it raises before the run.
    with pytest.raises(ValueError, match="magnetic model"):
        simulate(satellite, Environment(planetary_body=Earth()), DynamicsConfig(), state,
                 _solver("coupled_rk4", 0.1, 3.2e7), backend=backend,
                 resultsformat=ResultsFormat(N=1, total_torque=True))


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("actuator", ["wheels", "magnetorquers"])
@pytest.mark.parametrize("passive_first", [False, True])
def test_constellation_total_torque_uses_only_each_members_actuator_logs(
    backend: str, actuator: str, passive_first: bool
) -> None:
    """Only the controlled member has the commands needed to reconstruct its torque."""
    if actuator == "wheels":
        active, state = _wheel_case(0.5, (0.0, 0.0, 0.0))
    else:
        mtqs = [Magnetorquer((0.0, 0.0, 0.0), tuple(axis), 0.5) for axis in MTQ_AXES]
        adcs = ADCSSubsystem(sensors=[_magnetometer()], magnetorquers=mtqs, controller=BDot(1e4), N=1)
        active = Satellite(_geometry(False), adcs)
        state = State(AttitudeState(IDENTITY, (0.03, -0.02, 0.04)), _orbit())
    satellites = [active, Satellite(_geometry(False), ADCSSubsystem(N=1))]
    states = [state, State(AttitudeState(IDENTITY, (0.0, 0.0, 0.0)), _orbit())]
    if passive_first:
        satellites.reverse()
        states.reverse()
    result = simulate_constellation(
        satellites,
        Environment(planetary_body=Earth(), magnetic_field=IGRF14()),
        DynamicsConfig(),
        states,
        _solver("coupled_rk4", 0.5, 1.0),
        backend=backend,
        resultsformat=ResultsFormat(N=1, total_torque=True),
        onboard_inputs=OnboardInputs(
            attitude="ideal", angular_rate="ideal", wheel_momentum="ideal"
        ),
    )
    passive = result.satellites["sat_000" if passive_first else "sat_001"]
    controlled = result.satellites["sat_001" if passive_first else "sat_000"]
    np.testing.assert_array_equal(passive.fields["total_torque"], np.zeros((3, 3)))
    assert np.linalg.norm(controlled.fields["total_torque"][1]) > 0.0
    for member in (passive, controlled):
        assert "commanded_wheel_torque" not in member.fields
        assert "commanded_magnetic_dipole" not in member.fields


@pytest.mark.parametrize("backend", BACKENDS)
def test_constellation_totals_include_each_satellites_actuators(backend: str) -> None:
    mtqs = [Magnetorquer((0.0, 0.0, 0.0), tuple(axis), 0.5) for axis in MTQ_AXES]
    satellite = Satellite(_geometry(False), ADCSSubsystem(sensors=[_magnetometer()], magnetorquers=mtqs,
                                                          thrusters=[_thruster()], controller=BDot(1e4), N=1))
    r0 = RADIUS + 400e3
    speed = np.sqrt(MU / r0)
    states = [
        State(AttitudeState((0.98, 0.1, -0.1, 0.1), (0.03, -0.02, 0.04)), _orbit()),
        State(AttitudeState(IDENTITY, (-0.02, 0.03, 0.01)),
              OrbitalState.from_cartesian((0.0, r0, 0.0), (-speed, 0.0, 0.0), EPOCH)),
    ]
    names = ("magnetorquer_torque", "thruster_torque", "thruster_force", "AOCS_torque", "AOCS_force",
             "total_torque", "total_force", "environmental_torque", "environmental_force", "gravity_force",
             "magnetic_field", "commanded_magnetic_dipole", "satellite_position")
    result = simulate_constellation(
        satellite, Environment(planetary_body=Earth(), magnetic_field=IGRF14()), DynamicsConfig(), states,
        _solver("coupled_rk4", 0.5, 5.0), backend=backend,
        resultsformat=ResultsFormat(N=1, **{name: True for name in names}))
    position, direction, thrust, bias = THRUSTER
    force_b = (thrust + bias) * direction
    torques = []
    for sat in result.satellites.values():
        out = sat.fields
        dcms = np.array([_dcm(q) for q in out["satellite_attitude"]])
        field_b = np.einsum("kij,kj->ki", dcms, out["magnetic_field"])
        mtq = np.cross(out["commanded_magnetic_dipole"] @ MTQ_AXES, field_b)
        assert np.all(np.linalg.norm(mtq[1:], axis=1) > 0.0)
        np.testing.assert_allclose(out["magnetorquer_torque"], mtq, rtol=1e-9, atol=1e-20)
        np.testing.assert_allclose(out["total_torque"], mtq + np.cross(position, force_b), rtol=1e-9, atol=1e-20)
        np.testing.assert_allclose(out["thruster_force"], np.einsum("kji,j->ki", dcms, force_b), rtol=1e-12)
        np.testing.assert_array_equal(out["total_force"], out["gravity_force"] + out["thruster_force"])
        np.testing.assert_array_equal(out["environmental_force"], 0.0)
        torques.append(out["magnetorquer_torque"])
    assert not np.array_equal(torques[0], torques[1])


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("kind", COUPLED)
@pytest.mark.parametrize("pair", [False, True], ids=["one-jet", "balanced-pair"])
def test_body_impulse_from_one_full_thrust_pulse(backend: str, kind: str, pair: bool) -> None:
    """Fire for 125 ms, then coast. The second jet cancels force and doubles torque."""
    duration = 0.125
    jets = [
        Thruster((sign * 0.2, 0.0, 0.0), (0.0, sign, 0.0), thrust=0.1, isp=220.0)
        for sign in ((1.0, -1.0) if pair else (1.0,))
    ]
    machine = ADCSStateMachine(
        initial="burn",
        modes=[
            ADCSMode("burn", actuators={"Thruster": True}),
            ADCSMode("coast", actuators={"Thruster": False}),
        ],
        timeline=[(duration, "coast")],
    )
    satellite = Satellite(
        SatelliteGeometry(mass=4.0, inertia=np.eye(3)),
        ADCSSubsystem(thrusters=jets, state_machine=machine),
    )
    result = simulate(
        satellite,
        Environment(),
        DynamicsConfig(forces=[], torques=[]),
        State(AttitudeState(IDENTITY, np.zeros(3)), _orbit()),
        _solver(kind, duration, 2 * duration),
        backend=backend,
        resultsformat=ResultsFormat(
            N=1, thruster_force=True, thruster_torque=True, satellite_rate=True
        ),
    )
    out = result.satellites["sat_000"].fields
    # At ignition the body and inertial frames coincide. The body force is
    # constant over the pulse. Only its inertial representation rotates.
    impulse_y = 0.0 if pair else 0.0125  # 0.1 N for 1/8 s
    angular_z = 0.005 if pair else 0.0025  # 0.2 m lever arm per jet
    np.testing.assert_allclose(duration * out["thruster_force"][0], [0, impulse_y, 0], atol=1e-15)
    np.testing.assert_allclose(duration * out["thruster_torque"][0], [0, 0, angular_z], atol=1e-15)
    np.testing.assert_array_equal(out["thruster_force"][1:], 0.0)
    np.testing.assert_array_equal(out["thruster_torque"][1:], 0.0)
    # With Izz = 1 kg m², angular impulse equals the rate increment.
    expected_rate = [[0, 0, 0], [0, 0, angular_z], [0, 0, angular_z]]
    np.testing.assert_allclose(out["satellite_rate"], expected_rate, atol=1e-13, rtol=0.0)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("kind", COUPLED)
@pytest.mark.parametrize("retry", [False, True])
def test_minimum_pulse_preserves_angular_impulse_or_reports_shortfall(
    backend: str, kind: str, retry: bool
) -> None:
    from GenADCS.backends.shared.thruster_pulses import plan_thruster_pulses

    jets = [
        Thruster((s * 0.2, 0.0, 0.0), (0.0, s, 0.0), thrust=0.1, isp=220.0) for s in (1.0, -1.0)
    ]
    plan = plan_thruster_pulses(
        jets,
        [0.125, 0.125],
        minimum_on_time_s=[0.10, 0.15],
        interval_s=0.25,
        adcs_period_s=0.125,
        retry_once=retry,
    )
    first, second = plan.pulses
    np.testing.assert_allclose(first.residual_Nms, [0, 0, 0.005], atol=1e-16)
    assert first.fired_s == 0 and second.fired_s == (0.25 if retry else 0)
    discarded = np.add(first.discarded_Nms, second.discarded_Nms)
    np.testing.assert_allclose(discarded, [0, 0, 0 if retry else 0.01], atol=1e-16)
    satellite = Satellite(
        SatelliteGeometry(mass=4.0, inertia=np.eye(3)),
        ADCSSubsystem(thrusters=jets, state_machine=plan.state_machine),
    )
    result = simulate(
        satellite,
        Environment(),
        DynamicsConfig(forces=[], torques=[]),
        State(AttitudeState(IDENTITY, np.zeros(3)), _orbit()),
        _solver(kind, 0.125, 0.625),
        backend=backend,
        resultsformat=ResultsFormat(
            N=1, thruster_force=True, thruster_torque=True, satellite_rate=True
        ),
    )
    out = result.satellites["sat_000"].fields
    np.testing.assert_array_equal(out["thruster_force"], 0.0)
    torque = np.zeros((6, 3))
    rate = np.zeros((6, 3))
    if retry:
        torque[2:4, 2] = 0.04
        rate[3:, 2] = [0.005, 0.01, 0.01]
    np.testing.assert_allclose(out["thruster_torque"], torque, atol=1e-15)
    np.testing.assert_allclose(out["satellite_rate"], rate, atol=1e-13, rtol=0.0)


def test_pulse_minimum_boundaries_and_expiration() -> None:
    from GenADCS.backends.shared.thruster_pulses import plan_thruster_pulses

    jets = [Thruster((0.2, 0, 0), (0, 1, 0), 0.1, 220)]
    options: dict[str, Any] = {
        "minimum_on_time_s": [0.15],
        "interval_s": 0.25,
        "adcs_period_s": 0.05,
    }
    with pytest.raises(ValueError, match="unbalanced"):
        plan_thruster_pulses(jets, [0.15], **options)
    options["allow_side_force"] = True
    plan = plan_thruster_pulses(jets, [0.14999999999999997, 0.15, 0.1], **options)
    assert [p.fired_s for p in plan.pulses] == [0, 0.15, 0]
    assert tuple(plan.state_machine.timeline) == ((0.25, "burn"), (0.4, "coast"))
    plan = plan_thruster_pulses(jets, [0.05, 0.05, 0.10, 0.20, 0.1], retry_once=True, **options)
    assert [p.carried_out_s for p in plan.pulses] == [0.05, 0, 0.1, 0, 0]
    assert all(p.fired_s == 0 for p in plan.pulses)
    np.testing.assert_allclose(
        [p.discarded_Nms[2] for p in plan.pulses], [0, 0.002, 0, 0.006, 0.002], atol=1e-16
    )
    for invalid in (-1, np.inf, np.nan, 0.3, 0.175):
        with pytest.raises(ValueError):
            plan_thruster_pulses(jets, [invalid], **options)
