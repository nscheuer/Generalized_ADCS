"""End-to-end cross-backend differential tests through the public simulate() API."""

from __future__ import annotations

import numpy as np
import pytest

from GenADCS import (
    AttitudeSolver,
    AttitudeState,
    CoupledDOP853Propagator,
    CoupledRK4Propagator,
    CoupledSolver,
    DE421,
    DynamicsConfig,
    Environment,
    IGRF14,
    InternalState,
    KeplerianOrbitalPropagator,
    NRLMSISE00,
    OnboardInputs,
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
from GenADCS.backends.python.dynamics import (
    ProjectedAreaDragForceModel,
    ProjectedAreaDragTorqueModel,
    ProjectedAreaSRPForceModel,
    ProjectedAreaSRPTorqueModel,
    StaticGravityGradientModel,
    StaticResidualDipoleModel,
    ZonalForceModel,
)
from GenADCS.backends.python.hardware.ADCS_subsystem import (
    ADCSMode,
    ADCSStateMachine,
    ADCSSubsystem,
    AttitudeController,
    L2Allocator,
    MRPFeedbackLinearized,
    Magnetorquer,
    ReactionWheel,
)
from GenADCS.backends.python.hardware.ADCS_subsystem.estimator.attitude_estimator.attitude_mekf import (
    AttitudeMEKF,
)
from GenADCS.backends.python.hardware.ADCS_subsystem.goals import QuaternionGoal
from GenADCS.backends.python.hardware.ADCS_subsystem.sensors import (
    AutonomousStarTracker,
    CoarseSunSensor,
    GNSS,
    Gyroscope,
    Magnetometer,
)
from GenADCS.backends.python.hardware.OBC_subsystem import (
    After,
    Mode,
    OBCSubsystem,
    StateMachine,
    Transition,
)

BACKENDS = ("Python", "C", "Rust")
EPOCH_JD = 2451545.0


def _make_state(wheel_count: int = 0) -> State:
    env = Environment()
    mu = env.planetary_body.gravitational_parameter
    radius = 7_000_000.0
    speed = float(np.sqrt(mu / radius))
    internal = InternalState(wheel_momentum=np.zeros(wheel_count)) if wheel_count else InternalState()
    return State(
        AttitudeState([0.96, 0.1, -0.2, 0.15], [0.01, -0.02, 0.03]),
        OrbitalState.from_cartesian(
            [radius, 0.0, 0.0],
            [0.0, speed * 0.9, speed * 0.4358898943540673],
            EPOCH_JD,
        ),
        internal=internal,
    )


def _make_geometry() -> SatelliteGeometry:
    return SatelliteGeometry(
        mass=10.0,
        inertia=np.diag([0.12, 0.15, 0.18]),
    )


def _assert_results_match(
    results: dict[str, object],
    fields: tuple[str, ...],
    *,
    rtol: float = 1e-9,
    atol: float = 1e-9,
) -> None:
    ref = results["Python"].satellites["sat_000"]
    for backend in ("C", "Rust"):
        cur = results[backend].satellites["sat_000"]
        np.testing.assert_allclose(cur.times_s, ref.times_s, rtol=0.0, atol=1e-12)
        for field_name in fields:
            ref_arr = getattr(ref, field_name)
            cur_arr = getattr(cur, field_name)
            assert ref_arr is not None, f"Python missing field {field_name}"
            assert cur_arr is not None, f"{backend} missing field {field_name}"
            np.testing.assert_allclose(
                cur_arr,
                ref_arr,
                rtol=rtol,
                atol=atol,
                err_msg=f"Mismatch in {field_name} for backend {backend}",
            )


@pytest.mark.parametrize("propagator_kind", ["rk4", "dop853"])
def test_e2e_coupled_propagation_and_disturbances(propagator_kind: str) -> None:
    env = Environment(atmosphere=NRLMSISE00(), ephemeris=DE421(), magnetic_field=IGRF14())
    geom = _make_geometry()
    dynamics = DynamicsConfig(
        forces=[
            ZonalForceModel(geom, env, degrees=(2,)),
            ProjectedAreaDragForceModel(geom),
            ProjectedAreaSRPForceModel(geom),
        ],
        torques=[
            StaticGravityGradientModel(geom),
            ProjectedAreaDragTorqueModel(geom),
            ProjectedAreaSRPTorqueModel(geom),
            StaticResidualDipoleModel(np.array([0.01, -0.005, 0.008])),
        ],
    )
    if propagator_kind == "rk4":
        propagator = CoupledRK4Propagator(0.25)
        rtol, atol = 1e-10, 1e-9
    else:
        propagator = CoupledDOP853Propagator(0.5, rtol=1e-10, atol=1e-12)
        rtol, atol = 1e-8, 1e-8

    solver = CoupledSolver(propagator=propagator, tf=1.0)
    fmt = ResultsFormat(
        satellite_attitude=True,
        satellite_rate=True,
        satellite_position=True,
        satellite_velocity=True,
        relative_sun_vector=True,
        magnetic_field=True,
        eclipse_state=True,
        gravity_force=True,
        J2_force=True,
        aerodynamic_force=True,
        solar_radiation_force=True,
        gravity_gradient_torque=True,
        aerodynamic_torque=True,
        solar_radiation_torque=True,
        magnetic_torque=True,
        total_force=True,
        total_torque=True,
    )

    results = {
        backend: simulate(
            Satellite(geom),
            env,
            dynamics,
            _make_state(),
            solver,
            backend=backend,
            resultsformat=fmt,
        )
        for backend in BACKENDS
    }

    _assert_results_match(
        results,
        (
            "satellite_attitude",
            "satellite_rate",
            "satellite_position",
            "satellite_velocity",
            "relative_sun_vector",
            "magnetic_field",
            "eclipse_state",
            "gravity_force",
            "J2_force",
            "aerodynamic_force",
            "solar_radiation_force",
            "gravity_gradient_torque",
            "aerodynamic_torque",
            "solar_radiation_torque",
            "magnetic_torque",
            "total_force",
            "total_torque",
        ),
        rtol=rtol,
        atol=atol,
    )


def test_e2e_uncoupled_propagation() -> None:
    env = Environment(atmosphere=NRLMSISE00(), ephemeris=DE421(), magnetic_field=IGRF14())
    dynamics = DynamicsConfig()
    solver = Solver(
        orbital=OrbitalSolver(KeplerianOrbitalPropagator(0.25)),
        attitude=AttitudeSolver(RK4AttitudePropagator(0.25)),
        tf=1.0,
    )
    fmt = ResultsFormat(
        satellite_attitude=True,
        satellite_rate=True,
        satellite_position=True,
        satellite_velocity=True,
    )

    results = {
        backend: simulate(
            Satellite(_make_geometry()),
            env,
            dynamics,
            _make_state(),
            solver,
            backend=backend,
            resultsformat=fmt,
        )
        for backend in BACKENDS
    }

    _assert_results_match(
        results,
        (
            "satellite_attitude",
            "satellite_rate",
            "satellite_position",
            "satellite_velocity",
        ),
        rtol=1e-10,
        atol=1e-9,
    )


def test_e2e_standalone_controller_goal_allocator_and_disabled_actuator() -> None:
    env = Environment(atmosphere=NRLMSISE00(), ephemeris=DE421(), magnetic_field=IGRF14())
    dynamics = DynamicsConfig()
    solver = CoupledSolver(propagator=CoupledRK4Propagator(0.25), tf=1.5)

    wheels = [
        ReactionWheel((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), 1e-4, 0.05, 0.5, enabled=True),
        ReactionWheel((0.0, 0.0, 0.0), (0.0, 1.0, 0.0), 1e-4, 0.05, 0.5, enabled=True),
        ReactionWheel((0.0, 0.0, 0.0), (0.0, 0.0, 1.0), 1e-4, 0.05, 0.5, enabled=True),
        ReactionWheel((0.0, 0.0, 0.0), (1.0, 1.0, 1.0), 1e-4, 0.05, 0.5, enabled=False),
    ]
    torquers = [
        Magnetorquer((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), 0.2, enabled=False),
    ]
    adcs = ADCSSubsystem(
        N=1,
        controller=AttitudeController(feedback=MRPFeedbackLinearized(kp=0.08, kd=0.25), allocator=L2Allocator()),
        reaction_wheels=wheels,
        magnetorquers=torquers,
    )
    fmt = ResultsFormat(
        satellite_attitude=True,
        satellite_rate=True,
        satellite_wheel_momenta=True,
        goal_attitude=True,
        goal_rate=True,
        reference_torque=True,
        commanded_wheel_torque=True,
        commanded_magnetic_dipole=True,
    )

    results = {
        backend: simulate(
            Satellite(_make_geometry(), adcs=adcs),
            env,
            dynamics,
            _make_state(wheel_count=len(wheels)),
            solver,
            backend=backend,
            resultsformat=fmt,
            onboard_inputs=OnboardInputs(angular_rate="ideal", wheel_momentum="ideal"),
        )
        for backend in BACKENDS
    }

    _assert_results_match(
        results,
        (
            "satellite_attitude",
            "satellite_rate",
            "satellite_wheel_momenta",
            "goal_attitude",
            "goal_rate",
            "reference_torque",
            "commanded_wheel_torque",
            "commanded_magnetic_dipole",
        ),
        rtol=1e-9,
        atol=1e-9,
    )

    py_res = results["Python"].satellites["sat_000"]
    np.testing.assert_allclose(py_res.commanded_wheel_torque[:, 3], 0.0, atol=1e-15)
    np.testing.assert_allclose(py_res.commanded_magnetic_dipole, 0.0, atol=1e-15)


def test_e2e_sensors_and_estimator() -> None:
    env = Environment(atmosphere=NRLMSISE00(), ephemeris=DE421(), magnetic_field=IGRF14())
    dynamics = DynamicsConfig()
    solver = CoupledSolver(propagator=CoupledRK4Propagator(0.25), tf=1.0)

    zeros3 = np.zeros(3)
    quat_id = np.array([1.0, 0.0, 0.0, 0.0])
    cov3 = np.eye(3) * 1e-8
    adcs = ADCSSubsystem(
        N=1,
        sensors=[
            Gyroscope(zeros3, quat_id, quat_id, 10.0, cov3, zeros3),
            Magnetometer(zeros3, quat_id, quat_id, 1e-3, cov3 * 1e-6, zeros3),
            AutonomousStarTracker(zeros3, quat_id, quat_id, 10.0, cov3, zeros3),
            CoarseSunSensor(zeros3, quat_id, quat_id, np.array([1.0, 0.0, 0.0]), 1.0, 10.0, 1e-8, 0.0, np.pi / 2),
            GNSS(np.eye(6) * 1.0, np.zeros(6)),
        ],
        estimator=AttitudeMEKF(
            quaternion=np.array([0.96, 0.1, -0.2, 0.15]),
            rate=np.array([0.01, -0.02, 0.03]),
            covariance=np.eye(6) * 1e-4,
            acceleration_psd=1e-6,
        ),
    )
    fmt = ResultsFormat(
        satellite_attitude=True,
        satellite_rate=True,
        gyroscope_clean=True,
        gyroscope_reading=True,
        magnetometer_clean=True,
        magnetometer_reading=True,
        autonomous_star_tracker_clean=True,
        autonomous_star_tracker_reading=True,
        coarse_sun_sensor_clean=True,
        coarse_sun_sensor_reading=True,
        gnss_clean=True,
        gnss_reading=True,
        estimated_attitude=True,
        estimated_rate=True,
        estimated_covariance=True,
        measurement_innovation=True,
        normalized_innovation_squared=True,
    )

    results = {
        backend: simulate(
            Satellite(_make_geometry(), adcs=adcs),
            env,
            dynamics,
            _make_state(),
            solver,
            backend=backend,
            resultsformat=fmt,
            seed=42,
            onboard_inputs=OnboardInputs(orbit="ideal"),
        )
        for backend in BACKENDS
    }

    _assert_results_match(
        results,
        (
            "satellite_attitude",
            "satellite_rate",
            "gyroscope_clean",
            "magnetometer_clean",
            "autonomous_star_tracker_clean",
            "coarse_sun_sensor_clean",
            "gnss_clean",
        ),
        rtol=1e-8,
        atol=1e-8,
    )
    # Every backend draws the same noise for the same seed, so the readings
    # match to rounding (the noise itself is 1e-7 to 1 per component).
    _assert_results_match(
        results,
        (
            "gyroscope_reading",
            "autonomous_star_tracker_reading",
            "coarse_sun_sensor_reading",
            "magnetometer_reading",
            "gnss_reading",
        ),
        rtol=1e-12,
        atol=1e-15,
    )
    # The C++ and Rust filters see identical readings and agree to rounding.
    native = [results[backend].satellites["sat_000"] for backend in ("C", "Rust")]
    for field_name in ("estimated_attitude", "estimated_rate", "estimated_covariance"):
        np.testing.assert_allclose(
            getattr(native[0], field_name),
            getattr(native[1], field_name),
            rtol=1e-12,
            atol=1e-14,
            err_msg=f"Mismatch in {field_name} between C and Rust",
        )
    # The Python MEKF differs from the native filters by up to 5e-5 here.
    _assert_results_match(results, ("estimated_attitude", "estimated_rate"), rtol=0.0, atol=1e-4)
    _assert_results_match(results, ("estimated_covariance",), rtol=0.0, atol=5e-9)


def test_e2e_state_machine_and_obc() -> None:
    env = Environment(atmosphere=NRLMSISE00(), ephemeris=DE421(), magnetic_field=IGRF14())
    dynamics = DynamicsConfig()
    solver = CoupledSolver(propagator=CoupledRK4Propagator(0.25), tf=2.0)

    wheels = [
        ReactionWheel((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), 1e-4, 0.05, 0.5),
        ReactionWheel((0.0, 0.0, 0.0), (0.0, 1.0, 0.0), 1e-4, 0.05, 0.5),
        ReactionWheel((0.0, 0.0, 0.0), (0.0, 0.0, 1.0), 1e-4, 0.05, 0.5),
    ]
    detumble_mode = ADCSMode(
        name="DETUMBLE",
        goal=QuaternionGoal([1.0, 0.0, 0.0, 0.0]),
        controller=AttitudeController(feedback=MRPFeedbackLinearized(kp=0.05, kd=0.2), allocator=L2Allocator()),
    )
    pointing_mode = ADCSMode(
        name="POINTING",
        goal=QuaternionGoal([0.0, 1.0, 0.0, 0.0]),
        controller=AttitudeController(feedback=MRPFeedbackLinearized(kp=0.1, kd=0.3), allocator=L2Allocator()),
    )
    adcs_sm = ADCSStateMachine(
        initial="DETUMBLE",
        modes=[detumble_mode, pointing_mode],
    )
    obc = OBCSubsystem(
        state_machine=StateMachine(
            initial="DETUMBLE",
            modes=[
                Mode(name="DETUMBLE"),
                Mode(name="POINTING"),
            ],
            transitions=[
                Transition(source="DETUMBLE", target="POINTING", trigger=After(1.0)),
            ],
        )
    )
    adcs = ADCSSubsystem(
        N=1,
        state_machine=adcs_sm,
        reaction_wheels=wheels,
    )
    fmt = ResultsFormat(
        satellite_attitude=True,
        satellite_rate=True,
        satellite_wheel_momenta=True,
        obc_mode=True,
        adcs_mode=True,
        adcs_goal=True,
        commanded_wheel_torque=True,
    )

    results = {
        backend: simulate(
            Satellite(_make_geometry(), adcs=adcs, obc=obc),
            env,
            dynamics,
            _make_state(wheel_count=len(wheels)),
            solver,
            backend=backend,
            resultsformat=fmt,
            onboard_inputs=OnboardInputs(
                attitude="ideal", angular_rate="ideal", wheel_momentum="ideal"
            ),
        )
        for backend in BACKENDS
    }

    _assert_results_match(
        results,
        (
            "satellite_attitude",
            "satellite_rate",
            "satellite_wheel_momenta",
            "obc_mode",
            "adcs_mode",
            "adcs_goal",
            "commanded_wheel_torque",
        ),
        rtol=1e-9,
        atol=1e-9,
    )
