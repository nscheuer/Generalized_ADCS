"""Check wheel allocation, magnetic dumping and angular momentum through simulate()."""

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from GenADCS import (
    IGRF14,
    ADCSSubsystem,
    AttitudeState,
    CoupledRK4Propagator,
    CoupledSolver,
    DynamicsConfig,
    Environment,
    Magnetorquer,
    OnboardInputs,
    OrbitalState,
    ReactionWheel,
    ResultsFormat,
    Satellite,
    SatelliteGeometry,
    State,
    WheelMomentumState,
    simulate,
)
from GenADCS.backends.python.hardware import (
    ADCSMode,
    ADCSStateMachine,
    AttitudeController,
    HoganSchaubManagement,
    L2Allocator,
    LInfinityAllocator,
    QuaternionPD,
)
from GenADCS.backends.python.hardware.ADCS_subsystem.controllers.allocator import (
    LPAllocator,
    QPAllocator,
)
from GenADCS.backends.python.hardware.ADCS_subsystem.goals import QuaternionGoal
from GenADCS.backends.python.hardware.ADCS_subsystem.sensors import Magnetometer

BACKENDS = ("Python", "C", "Rust")
ALLOCATORS = (L2Allocator, LInfinityAllocator, LPAllocator, QPAllocator)
INERTIA = np.array([[0.1, 0.01, -0.015], [0.01, 0.09, 0.002], [-0.015, 0.002, 0.12]])
ATTITUDE = np.array([0.5, -0.5, 0.5, 0.5])
DT = 0.1
LIMITS = np.array([0.0002, 0.001, 0.001, 0.001])


def _hold(backend, allocator, rate, momentum, dump=False):
    axes = np.eye(3) if dump else np.vstack((np.eye(3), [1.0, 0.0, 0.0]))
    limits = np.full(3, 0.001) if dump else LIMITS
    origin = (0.0, 0.0, 0.0)
    wheels = [
        ReactionWheel(origin, tuple(axis), 0.001, limit, 0.05)
        for axis, limit in zip(axes, limits, strict=True)
    ]
    controller = AttitudeController(
        feedback=QuaternionPD(kp=0.01, kd=0.05),
        allocator=allocator(),
        desaturation=HoganSchaubManagement(gain=0.1, mtq_gain=0.001 if dump else 0.0),
    )
    adcs = ADCSSubsystem(
        reaction_wheels=wheels,
        N=1,
        state_machine=ADCSStateMachine(
            initial="hold",
            modes=[
                ADCSMode("hold", goal=QuaternionGoal(ATTITUDE), controller=controller)
            ],
        ),
    )
    if dump:
        identity = np.array([1.0, 0.0, 0.0, 0.0])
        adcs.magnetorquers = [Magnetorquer(origin, tuple(a), 0.2) for a in np.eye(3)]
        adcs.sensors = [
            Magnetometer(
                np.zeros(3), identity, identity, 1.0, 1e-28 * np.eye(3), np.zeros(3)
            )
        ]
    state = State(
        AttitudeState(ATTITUDE, rate),
        OrbitalState.from_cartesian(
            (6_900_000.0, 0.0, 0.0), (0.0, 5100.0, 5600.0), 2_461_000.5
        ),
        WheelMomentumState(wheel_momentum=momentum),
    )
    return simulate(
        Satellite(SatelliteGeometry(4.0, INERTIA), adcs),
        Environment(magnetic_field=IGRF14()),
        DynamicsConfig(forces=[], torques=[]),
        state,
        CoupledSolver(CoupledRK4Propagator(DT), tf=4.0, progress=False),
        backend=backend,
        resultsformat=ResultsFormat(
            satellite_attitude=True,
            satellite_rate=True,
            satellite_wheel_momenta=True,
            reference_torque=True,
            commanded_wheel_torque=True,
            commanded_magnetic_dipole=dump,
            magnetometer_reading=dump,
        ),
        onboard_inputs=OnboardInputs(
            attitude="ideal", angular_rate="ideal", wheel_momentum="ideal"
        ),
    ).satellites["sat_000"]


def _pd_torque(sat, body_momentum):
    # Independently form q_goal * inv(q), using SciPy's scalar-last convention.
    rotation = Rotation.from_quat(sat.satellite_attitude[:, [1, 2, 3, 0]])
    goal = Rotation.from_quat(ATTITUDE[[1, 2, 3, 0]])
    error = (goal * rotation.inv()).as_quat()
    assert np.all(error[:, 3] > 0.0)
    omega = sat.satellite_rate
    expected = -0.01 * error[:, :3] - 0.05 * omega + np.cross(omega, body_momentum)
    np.testing.assert_allclose(sat.reference_torque, expected, atol=1e-13, rtol=0)
    return expected


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("allocator", ALLOCATORS)
def test_bounded_nullspace_transfer_keeps_body_at_rest(backend, allocator):
    # Parallel x wheels start with a difference of 0.010 N m s. Its projected
    # bias is +/-0.0005 N m. The weaker wheel caps BOTH commands at 0.0002
    # for all 4 s. Clipping them separately would torque the bus.
    initial = np.array([0.006, 0.0, 0.0, -0.004])
    sat = _hold(backend, allocator, np.zeros(3), initial)
    t = np.arange(41) * DT
    command = np.array([0.0002, 0.0, 0.0, -0.0002])
    np.testing.assert_allclose(
        sat.commanded_wheel_torque, np.tile(command, (41, 1)), atol=1e-14, rtol=0
    )
    np.testing.assert_allclose(
        sat.satellite_wheel_momenta, initial - t[:, None] * command, atol=1e-13, rtol=0
    )
    np.testing.assert_allclose(sat.satellite_rate, 0.0, atol=1e-13, rtol=0)


@pytest.mark.parametrize("backend", BACKENDS)
def test_linfinity_recovers_an_attainable_torque_with_unequal_limits(backend):
    # At the initial goal, -Kd * wx = -0.0008 N m. Equal sharing would
    # overload wheel 0. The bounded solution uses 2/3 of each x wheel's limit.
    sat = _hold(backend, LInfinityAllocator, (0.016, 0.0, 0.0), np.zeros(4))
    u = sat.commanded_wheel_torque
    np.testing.assert_allclose(
        u[0, [0, 3]], -2.0 * LIMITS[[0, 3]] / 3.0, atol=1e-13, rtol=0
    )
    assert np.all(np.abs(u) <= LIMITS + 1e-14)
    achieved = np.column_stack((u[:, 0] + u[:, 3], u[:, 1], u[:, 2]))
    h = sat.satellite_wheel_momenta
    total = sat.satellite_rate @ INERTIA + np.column_stack(
        (h[:, 0] + h[:, 3], h[:, 1], h[:, 2])
    )
    np.testing.assert_allclose(achieved, _pd_torque(sat, total), atol=1e-12, rtol=0)
    assert np.linalg.norm(sat.satellite_rate[-1]) < 0.001


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("allocator", ALLOCATORS)
def test_dump_compensation_and_inertial_momentum_balance(backend, allocator):
    sat = _hold(
        backend, allocator, (-0.001, 0.0005, 0.0005), [0.008, 0.002, 0.003], dump=True
    )
    h = sat.satellite_wheel_momenta
    field = sat.magnetometer_reading
    # Three orthogonal wheels and three aligned magnetorquers. At least
    # one commanded dipole saturates, so compensating the ideal m would fail.
    desired = 0.001 * np.cross(h, field) / np.sum(field**2, axis=1)[:, None]
    assert np.max(np.abs(desired)) > 0.2
    m = np.clip(desired, -0.2, 0.2)
    if allocator in (LPAllocator, QPAllocator):
        # These point with the magnetorquers too and scale the dump to fit.
        assert sat.commanded_magnetic_dipole is not None
        m = sat.commanded_magnetic_dipole
        np.testing.assert_array_less(np.abs(m), 0.2 + 1e-15)
    np.testing.assert_allclose(sat.commanded_magnetic_dipole, m, atol=1e-12, rtol=0)
    torque = sat.commanded_wheel_torque + np.cross(m, field)
    body_momentum = sat.satellite_rate @ INERTIA + h
    np.testing.assert_allclose(
        torque, _pd_torque(sat, body_momentum), atol=1e-12, rtol=0
    )

    # Only the external magnetic torque changes total inertial momentum.
    # Hold m[k] for the whole interval. Rotate both endpoint torques from
    # body to inertial before trapezoidal integration. Allow for quadrature
    # error at 0.1 s and magnetometer noise of 1e-14 T per component.
    body_to_inertial = Rotation.from_quat(sat.satellite_attitude[:, [1, 2, 3, 0]]).inv()
    total = body_to_inertial.apply(body_momentum)
    start = body_to_inertial[:-1].apply(np.cross(m[:-1], field[:-1]))
    end = body_to_inertial[1:].apply(np.cross(m[:-1], field[1:]))
    impulse = np.cumsum(0.5 * DT * (start + end), axis=0)
    assert np.linalg.norm(impulse[-1]) > 1e-5
    np.testing.assert_allclose(total[1:] - total[0], impulse, atol=1e-10, rtol=0)
