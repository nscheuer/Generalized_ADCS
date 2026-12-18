"""Nadir tracking through actual loss and return of the Sun direction."""

import numpy as np
import pytest

from GenADCS import (
    DE421,
    IGRF14,
    ADCSSubsystem,
    AttitudeState,
    CoupledRK4Propagator,
    CoupledSolver,
    DynamicsConfig,
    Earth,
    Environment,
    OnboardInputs,
    OrbitalState,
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
    QuaternionPD,
    ReactionWheel,
)
from GenADCS.backends.python.hardware.ADCS_subsystem import (
    AttitudeQUEST,
    AttitudeREQUEST,
    AttitudeTRIAD,
)
from GenADCS.backends.python.hardware.ADCS_subsystem.goals import NadirGoal
from GenADCS.backends.python.hardware.ADCS_subsystem.sensors import (
    FineSunSensor,
    Gyroscope,
    Magnetometer,
)


def _satellite(estimator: AttitudeQUEST | AttitudeTRIAD | AttitudeREQUEST) -> Satellite:
    zero = np.zeros(3)
    identity = np.array([1.0, 0.0, 0.0, 0.0])
    # Cover all six cube faces so the Sun cannot leave the field of view
    # just because the spacecraft rotates.
    s = np.sqrt(0.5)
    mounts = [
        identity,
        (0, 1, 0, 0),
        (s, 0, s, 0),
        (s, 0, -s, 0),
        (s, s, 0, 0),
        (s, -s, 0, 0),
    ]
    sensors: list[Gyroscope | Magnetometer | FineSunSensor] = [
        Gyroscope(zero, identity, identity, 1.0, 1e-18 * np.eye(3), zero),
        Magnetometer(zero, identity, identity, 1.0, 1e-18 * np.eye(3), zero),
    ]
    for mount in mounts:
        sensors.append(
            FineSunSensor(
                zero,
                np.asarray(mount, dtype=float),
                identity,
                1e-10 * np.eye(2),
                np.zeros(2),
                np.deg2rad([65.0, 65.0]),
            )
        )
    controller = AttitudeController(feedback=QuaternionPD(kp=0.0006, kd=0.008))
    mode = ADCSMode("track", goal=NadirGoal(), controller=controller, estimator=estimator)
    adcs = ADCSSubsystem(
        N=1,
        sensors=sensors,
        reaction_wheels=[
            ReactionWheel((0.0, 0.0, 0.0), axis, 1e-5, 0.01, 0.5)
            for axis in ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))
        ],
        state_machine=ADCSStateMachine(initial="track", modes=[mode]),
    )
    return Satellite(SatelliteGeometry(4.0, 0.1 * np.eye(3)), adcs)


@pytest.mark.parametrize("backend", ["Python", "C", "Rust"])
@pytest.mark.parametrize("kind", ["QUEST", "TRIAD", "REQUEST", "short-memory REQUEST"])
def test_nadir_tracking_across_eclipse(backend: str, kind: str) -> None:
    estimator = {
        "QUEST": AttitudeQUEST,
        "TRIAD": AttitudeTRIAD,
        "REQUEST": AttitudeREQUEST,
        "short-memory REQUEST": lambda: AttitudeREQUEST(rho=1e-5),
    }[kind]()
    # Start aligned on a circular orbit. At -Z with velocity +X, nadir
    # rotates about -Y at the orbital mean motion.
    earth = Earth()
    radius = 6_878_137.0
    n = np.sqrt(earth.gravitational_parameter / radius**3)
    state = State(
        AttitudeState(np.array([1.0, 0.0, 0.0, 0.0]), np.array([0.0, -n, 0.0])),
        OrbitalState.from_cartesian(
            (0.0, 0.0, -radius),
            (n * radius, 0.0, 0.0),
            julian_date=2_461_000.5,
        ),
        WheelMomentumState(wheel_momentum=[0.0] * 3),
    )
    run = simulate(
        _satellite(estimator),
        Environment(planetary_body=earth, magnetic_field=IGRF14(), ephemeris=DE421()),
        DynamicsConfig(),
        state,
        CoupledSolver(CoupledRK4Propagator(dt=5.0), tf=3400.0, progress=False),
        onboard_inputs=OnboardInputs(orbit="ideal", wheel_momentum="ideal", on_missing="inhibit"),
        backend=backend,
        seed=3,
        resultsformat=ResultsFormat(
            eclipse_state=True,
            commanded_wheel_torque=True,
            estimated_attitude_covariance=True,
            estimated_attitude=True,
            satellite_rate=True,
            satellite_attitude=True,
            fine_sun_sensor_reading=True,
        ),
    ).satellites["sat_000"]

    assert run.eclipse_state is not None and run.fine_sun_sensor_reading is not None
    assert run.estimated_attitude_covariance is not None and run.commanded_wheel_torque is not None
    assert run.satellite_attitude is not None and run.estimated_attitude is not None
    assert run.satellite_rate is not None
    dark = run.eclipse_state[:, 0] == 0
    assert not dark[0] and not dark[-1] and np.count_nonzero(np.diff(dark)) == 2
    np.testing.assert_array_equal(np.isnan(run.fine_sun_sensor_reading).all(axis=1), dark)
    first, last = np.flatnonzero(dark)[[0, -1]]
    lost = np.isnan(run.estimated_attitude_covariance).all(axis=1)
    command = run.commanded_wheel_torque
    speed = np.linalg.norm(run.satellite_rate, axis=1)
    assert np.isfinite(command).all()
    if kind == "REQUEST":
        # The default recursive estimator still has two independent
        # directions in its history. Eclipse alone must not stop feedback.
        assert np.isfinite(run.estimated_attitude_covariance).all()
        assert np.any(command[dark] != 0.0)
    else:
        if kind == "short-memory REQUEST":
            # Previous Sun measurements lose weight on successive updates.
            assert lost[first + 2 : last + 1].all()
        else:
            np.testing.assert_array_equal(lost, dark)
        np.testing.assert_array_equal(command[lost], 0.0)
        # With spherical inertia and no external torque, the gyroscopic
        # term can turn the rate vector but cannot change its magnitude.
        np.testing.assert_allclose(speed[lost], speed[lost][0], rtol=1e-10)

    assert np.isfinite(run.estimated_attitude_covariance[~dark]).all()
    assert np.any(command[first - 1] != 0.0) and np.any(command[last + 1] != 0.0)
    # A small deceleration after reacquisition corrects the drift. The
    # speed must not run away, and must return to orbital rate by the end.
    assert np.max(speed) < 1.01 * n
    np.testing.assert_allclose(speed[-1], n, rtol=0.01)
    # Treat opposite quaternion signs as the same physical attitude.
    dots = np.sum(run.satellite_attitude * run.estimated_attitude, axis=1)
    assert np.all(np.abs(dots[~lost]) > np.cos(np.deg2rad(0.1) / 2))


@pytest.mark.parametrize("backend", ["Python", "C", "Rust"])
def test_request_waits_for_a_solution_when_starting_in_shadow(backend: str) -> None:
    earth = Earth()
    radius = 6_878_137.0
    n = np.sqrt(earth.gravitational_parameter / radius**3)
    state = State(
        AttitudeState(np.array([1.0, 0.0, 0.0, 0.0]), np.array([0.0, -n, 0.0])),
        OrbitalState.from_cartesian(
            (radius, 0.0, 0.0),
            (0.0, 0.0, n * radius),
            julian_date=2_461_000.5,
        ),
        WheelMomentumState(wheel_momentum=[0.0] * 3),
    )
    run = simulate(
        _satellite(AttitudeREQUEST()),
        Environment(planetary_body=earth, magnetic_field=IGRF14(), ephemeris=DE421()),
        DynamicsConfig(),
        state,
        CoupledSolver(CoupledRK4Propagator(dt=1.0), tf=30.0, progress=False),
        onboard_inputs=OnboardInputs(orbit="ideal", wheel_momentum="ideal", on_missing="inhibit"),
        backend=backend,
        seed=3,
        resultsformat=ResultsFormat(
            eclipse_state=True,
            estimated_attitude_covariance=True,
            commanded_wheel_torque=True,
            reaction_wheel_torque=True,
        ),
    ).satellites["sat_000"]
    # A single magnetometer cannot resolve attitude at the first sample.
    # Later observations of the changing field can provide a solution in shadow.
    assert run.eclipse_state is not None and run.estimated_attitude_covariance is not None
    assert run.commanded_wheel_torque is not None and run.reaction_wheel_torque is not None
    assert np.all(run.eclipse_state[:, 0] == 0)
    ready = np.isfinite(run.estimated_attitude_covariance).all(axis=1)
    assert not ready[0] and ready.any()
    np.testing.assert_array_equal(run.commanded_wheel_torque[~ready], 0.0)
    np.testing.assert_array_equal(run.reaction_wheel_torque[~ready], 0.0)
    assert np.any(np.abs(run.commanded_wheel_torque[ready]) > 1e-12)
