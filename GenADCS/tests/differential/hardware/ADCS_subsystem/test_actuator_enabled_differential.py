"""Fast differential regression tests for actuator enabled flags across Python, C++, and Rust."""

from importlib import import_module
import math

import numpy as np

from GenADCS import (
    ADCSSubsystem,
    AttitudeState,
    CoupledRK4Propagator,
    CoupledSolver,
    DE421,
    DynamicsConfig,
    Earth,
    Environment,
    Magnetorquer,
    OnboardInputs,
    OrbitalState,
    ReactionWheel,
    ResultsFormat,
    Satellite,
    SatelliteGeometry,
    State,
    Thruster,
    simulate,
)
from GenADCS.backends.python.environment import IGRF14
from GenADCS.backends.python.hardware import (
    AttitudeController,
    BDot,
    L2Allocator,
    MRPFeedbackLinearized,
)
from GenADCS.backends.python.hardware.ADCS_subsystem.sensors import (
    Gyroscope,
    Magnetometer,
)
from GenADCS.backends.python.state import WheelMomentumState

BACKENDS = ("Python", "C", "Rust")
BACKEND_MODULE_NAMES = ("python", "cpp", "rust")


def _gyro() -> Gyroscope:
    return Gyroscope(
        position=np.zeros(3),
        orientation=np.array([1.0, 0.0, 0.0, 0.0]),
        misalignment=np.array([1.0, 0.0, 0.0, 0.0]),
        saturation_value=10.0,
        noise=1e-30 * np.eye(3),
        bias=np.zeros(3),
    )


def _mag() -> Magnetometer:
    return Magnetometer(
        position=np.zeros(3),
        orientation=np.array([1.0, 0.0, 0.0, 0.0]),
        misalignment=np.array([1.0, 0.0, 0.0, 0.0]),
        saturation_value=1.0,
        noise=1e-30 * np.eye(3),
        bias=np.zeros(3),
    )


def _base_env_and_state(n_wheels: int = 0):
    earth = Earth()
    mu = earth.gravitational_parameter
    r0 = 6_878_137.0
    v0 = math.sqrt(mu / r0)
    env = Environment(planetary_body=earth, magnetic_field=IGRF14())
    dyn = DynamicsConfig(forces=[], torques=[])
    geom = SatelliteGeometry(
        mass=12.0, inertia=np.diag((0.15, 0.12, 0.08)), panels=[]
    )
    internal = WheelMomentumState(wheel_momentum=np.zeros(n_wheels))
    state = State(
        attitude=AttitudeState(
            orientation=(0.98, 0.1, -0.1, 0.1), rates=(0.03, -0.02, 0.04)
        ),
        orbit=OrbitalState.from_cartesian(
            (r0, 0.0, 0.0), (0.0, v0, 0.0), julian_date=2_461_000.5
        ),
        internal=internal,
    )
    return env, dyn, geom, state


def test_native_actuator_enabled_flag_api() -> None:
    """Native C++ and Rust ReactionWheel/Magnetorquer/Thruster expose enabled (default True)."""
    for mod_name in BACKEND_MODULE_NAMES:
        actuators = import_module(f"GenADCS.backends.{mod_name}.hardware")
        rw_default = actuators.ReactionWheel((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), 1e-3, 0.05, 0.5)
        assert rw_default.enabled is True
        rw_disabled = actuators.ReactionWheel(
            (0.0, 0.0, 0.0), (1.0, 0.0, 0.0), 1e-3, 0.05, 0.5, enabled=False
        )
        assert rw_disabled.enabled is False
        rw_disabled.enabled = True
        assert rw_disabled.enabled is True

        mtq_default = actuators.Magnetorquer((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), 0.2)
        assert mtq_default.enabled is True
        mtq_disabled = actuators.Magnetorquer(
            (0.0, 0.0, 0.0), (1.0, 0.0, 0.0), 0.2, enabled=False
        )
        assert mtq_disabled.enabled is False
        mtq_disabled.enabled = True
        assert mtq_disabled.enabled is True

        thr_default = actuators.Thruster((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), 0.1, 200.0)
        assert thr_default.enabled is True
        thr_disabled = actuators.Thruster(
            (0.0, 0.0, 0.0), (1.0, 0.0, 0.0), 0.1, 200.0, enabled=False
        )
        assert thr_disabled.enabled is False


def test_disabled_reaction_wheel_without_state_machine_differential() -> None:
    """Disabled RW produces zero commanded torque even without OBC or ADCS state machine."""
    wheels = [
        ReactionWheel((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), 1e-4, 0.02, 0.5, enabled=True),
        ReactionWheel((0.0, 0.0, 0.0), (0.0, 1.0, 0.0), 1e-4, 0.02, 0.5, enabled=False),
        ReactionWheel((0.0, 0.0, 0.0), (0.0, 0.0, 1.0), 1e-4, 0.02, 0.5, enabled=True),
    ]
    ctrl = AttitudeController(
        feedback=MRPFeedbackLinearized(kp=np.diag((0.05, 0.05, 0.05)), kd=np.diag((0.08, 0.08, 0.08))),
        allocator=L2Allocator(),
    )
    adcs = ADCSSubsystem(
        sensors=[_gyro()],
        reaction_wheels=wheels,
        controller=ctrl,
        N=1,
    )
    env, dyn, geom, state = _base_env_and_state(n_wheels=len(wheels))
    sat = Satellite(geometry=geom, adcs=adcs)
    solver = CoupledSolver(CoupledRK4Propagator(dt=0.5), tf=3.0)
    rf = ResultsFormat(
        N=1,
        satellite_attitude=True,
        satellite_rate=True,
        commanded_wheel_torque=True,
    )

    results = {
        b: simulate(
            sat,
            env,
            dyn,
            state,
            solver,
            backend=b,
            resultsformat=rf,
            onboard_inputs=OnboardInputs(angular_rate="ideal", wheel_momentum="ideal"),
        ).satellites["sat_000"]
        for b in BACKENDS
    }

    for b in BACKENDS:
        res = results[b]
        assert np.all(res.commanded_wheel_torque[:, 1] == 0.0), f"{b} disabled wheel generated torque"
        assert np.any(res.commanded_wheel_torque[:, 0] != 0.0), f"{b} enabled wheel 0 did not actuate"
        assert np.any(res.commanded_wheel_torque[:, 2] != 0.0), f"{b} enabled wheel 2 did not actuate"

    ref = results["Python"]
    for b in ("C", "Rust"):
        np.testing.assert_allclose(results[b].commanded_wheel_torque, ref.commanded_wheel_torque, rtol=1e-10, atol=1e-12)
        np.testing.assert_allclose(results[b].satellite_rate, ref.satellite_rate, rtol=1e-10, atol=1e-12)
        np.testing.assert_allclose(results[b].satellite_attitude, ref.satellite_attitude, rtol=1e-10, atol=1e-12)


def test_disabled_magnetorquer_without_state_machine_differential() -> None:
    """Disabled MTQ produces zero commanded dipole even without OBC or ADCS state machine."""
    mtqs = [
        Magnetorquer((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), 0.5, enabled=False),
        Magnetorquer((0.0, 0.0, 0.0), (0.0, 1.0, 0.0), 0.5, enabled=True),
        Magnetorquer((0.0, 0.0, 0.0), (0.0, 0.0, 1.0), 0.5, enabled=True),
    ]
    adcs = ADCSSubsystem(
        sensors=[_mag()],
        magnetorquers=mtqs,
        controller=BDot(1e4),
        N=1,
    )
    env, dyn, geom, state = _base_env_and_state(n_wheels=len(adcs.reaction_wheels))
    sat = Satellite(geometry=geom, adcs=adcs)
    solver = CoupledSolver(CoupledRK4Propagator(dt=0.5), tf=3.0)
    rf = ResultsFormat(
        N=1,
        satellite_attitude=True,
        satellite_rate=True,
        commanded_magnetic_dipole=True,
    )

    results = {
        b: simulate(sat, env, dyn, state, solver, backend=b, resultsformat=rf).satellites["sat_000"]
        for b in BACKENDS
    }

    for b in BACKENDS:
        res = results[b]
        assert np.all(res.commanded_magnetic_dipole[:, 0] == 0.0), f"{b} disabled MTQ generated dipole"
        assert np.any(res.commanded_magnetic_dipole[:, 1:] != 0.0), f"{b} enabled MTQs did not actuate"

    ref = results["Python"]
    for b in ("C", "Rust"):
        np.testing.assert_allclose(results[b].commanded_magnetic_dipole, ref.commanded_magnetic_dipole, rtol=1e-7, atol=1e-10)
        np.testing.assert_allclose(results[b].satellite_rate, ref.satellite_rate, rtol=1e-10, atol=1e-12)


def test_disabled_thruster_differential() -> None:
    """Disabled thruster generates zero force and zero torque across all backends."""
    env, dyn, geom, state = _base_env_and_state()
    state = State(
        attitude=AttitudeState(orientation=(1.0, 0.0, 0.0, 0.0), rates=(0.0, 0.0, 0.0)),
        orbit=state.orbit,
    )
    thr_active = Thruster((0.0, 0.2, 0.0), (1.0, 0.0, 0.0), thrust=0.4, isp=220.0, enabled=True)
    thr_failed = Thruster((0.0, -0.2, 0.0), (0.0, 1.0, 0.0), thrust=1.2, isp=220.0, enabled=False)

    sat_degraded = Satellite(
        geometry=geom,
        adcs=ADCSSubsystem(thrusters=[thr_active, thr_failed]),
    )
    sat_ref = Satellite(
        geometry=geom,
        adcs=ADCSSubsystem(thrusters=[thr_active]),
    )

    solver = CoupledSolver(CoupledRK4Propagator(dt=0.5), tf=4.0)
    rf = ResultsFormat(N=1, satellite_position=True, satellite_velocity=True, satellite_rate=True)

    ref_py = simulate(sat_ref, env, dyn, state, solver, backend="Python", resultsformat=rf).satellites["sat_000"]
    for b in BACKENDS:
        res = simulate(sat_degraded, env, dyn, state, solver, backend=b, resultsformat=rf).satellites["sat_000"]
        np.testing.assert_allclose(res.satellite_position, ref_py.satellite_position, rtol=1e-12, atol=1e-9)
        np.testing.assert_allclose(res.satellite_velocity, ref_py.satellite_velocity, rtol=1e-12, atol=1e-10)
        np.testing.assert_allclose(res.satellite_rate, ref_py.satellite_rate, rtol=1e-12, atol=1e-12)


def test_degraded_spacecraft_4rw_pyramid_differential() -> None:
    """4-wheel pyramid with 1 failed RW, 1 failed MTQ, and 1 failed thruster retains 3-axis control."""
    s = 1.0 / math.sqrt(3.0)
    wheels = [
        ReactionWheel((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), 1e-4, 0.03, 0.5, enabled=True),
        ReactionWheel((0.0, 0.0, 0.0), (0.0, 1.0, 0.0), 1e-4, 0.03, 0.5, enabled=False),
        ReactionWheel((0.0, 0.0, 0.0), (0.0, 0.0, 1.0), 1e-4, 0.03, 0.5, enabled=True),
        ReactionWheel((0.0, 0.0, 0.0), (s, s, s), 1e-4, 0.03, 0.5, enabled=True),
    ]
    mtqs = [
        Magnetorquer((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), 0.4, enabled=True),
        Magnetorquer((0.0, 0.0, 0.0), (0.0, 1.0, 0.0), 0.4, enabled=True),
        Magnetorquer((0.0, 0.0, 0.0), (0.0, 0.0, 1.0), 0.4, enabled=False),
    ]
    thrusters = [
        Thruster((0.1, 0.0, 0.0), (1.0, 0.0, 0.0), thrust=0.2, isp=210.0, enabled=False),
        Thruster((0.0, 0.0, 0.0), (0.0, 1.0, 0.0), thrust=0.1, isp=210.0, enabled=True),
    ]
    ctrl = AttitudeController(
        feedback=MRPFeedbackLinearized(kp=np.diag((0.05, 0.05, 0.05)), kd=np.diag((0.08, 0.08, 0.08))),
        allocator=L2Allocator(),
    )
    adcs = ADCSSubsystem(
        sensors=[_gyro()],
        reaction_wheels=wheels,
        magnetorquers=mtqs,
        thrusters=thrusters,
        controller=ctrl,
        N=1,
    )
    env, dyn, geom, state = _base_env_and_state(n_wheels=len(wheels))
    sat = Satellite(geometry=geom, adcs=adcs)
    solver = CoupledSolver(CoupledRK4Propagator(dt=0.5), tf=4.0)
    rf = ResultsFormat(
        N=1,
        satellite_attitude=True,
        satellite_rate=True,
        commanded_wheel_torque=True,
        commanded_magnetic_dipole=True,
    )

    results = {
        b: simulate(
            sat,
            env,
            dyn,
            state,
            solver,
            backend=b,
            resultsformat=rf,
            onboard_inputs=OnboardInputs(angular_rate="ideal", wheel_momentum="ideal"),
        ).satellites["sat_000"]
        for b in BACKENDS
    }

    for b in BACKENDS:
        res = results[b]
        assert np.all(res.commanded_wheel_torque[:, 1] == 0.0)
        assert np.all(res.commanded_magnetic_dipole[:, 2] == 0.0)
        assert np.any(res.commanded_wheel_torque[:, [0, 2, 3]] != 0.0)
        # Degraded 3-wheel configuration should damp initial body rates
        assert np.linalg.norm(res.satellite_rate[-1]) < np.linalg.norm(res.satellite_rate[0])

    ref = results["Python"]
    for b in ("C", "Rust"):
        np.testing.assert_allclose(results[b].commanded_wheel_torque, ref.commanded_wheel_torque, rtol=1e-10, atol=1e-12)
        np.testing.assert_allclose(results[b].commanded_magnetic_dipole, ref.commanded_magnetic_dipole, rtol=1e-7, atol=1e-10)
        np.testing.assert_allclose(results[b].satellite_rate, ref.satellite_rate, rtol=1e-10, atol=1e-12)
        np.testing.assert_allclose(results[b].satellite_attitude, ref.satellite_attitude, rtol=1e-10, atol=1e-12)
