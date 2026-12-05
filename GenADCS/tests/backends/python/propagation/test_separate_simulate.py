import numpy as np
import pytest

from GenADCS.backends.python import simulate
from GenADCS.backends.python.config import DynamicsConfig
from GenADCS.backends.python.environment import Environment
from GenADCS.backends.python.hardware import (
    ADCSMode,
    ADCSStateMachine,
    AttitudeController,
    L2Allocator,
    MRPFeedbackLinearized,
    NoDesaturation,
    Passthrough,
    ReactionWheel,
    Satellite,
    SatelliteGeometry,
)
from GenADCS.backends.python.hardware.ADCS_subsystem import ADCSSubsystem
from GenADCS.backends.python.hardware.ADCS_subsystem.estimator import AttitudeMEKF
from GenADCS.backends.python.hardware.ADCS_subsystem.goals import QuaternionGoal
from GenADCS.backends.python.hardware.ADCS_subsystem.sensors import Gyroscope
from GenADCS.backends.python.helpers.input_output.resultsformat import ResultsFormat
from GenADCS.backends.python.propagation import (
    KeplerianOrbitalPropagator,
    RK4AttitudePropagator,
)
from GenADCS.backends.python.propagation.uncoupled import _simulate_uncoupled_loop
from GenADCS.backends.python.solver import AttitudeSolver, OrbitalSolver, Solver
from GenADCS.backends.python.state import (
    AttitudeState,
    OrbitalState,
    State,
    WheelMomentumState,
)


def test_simulate_uses_one_compiled_loop_for_separate_propagators() -> None:
    environment = Environment()
    mu = environment.planetary_body.gravitational_parameter
    radius = 7_000_000.0
    state = State(
        AttitudeState(np.array([1.0, 0.0, 0.0, 0.0]), np.array([0.0, 0.0, 0.1])),
        OrbitalState.from_cartesian(
            [radius, 0.0, 0.0], [0.0, np.sqrt(mu / radius), 0.0], 2451545.0
        ),
    )
    satellite = Satellite(SatelliteGeometry(10.0, np.eye(3)))
    solver = Solver(
        orbital=OrbitalSolver(KeplerianOrbitalPropagator(0.25)),
        attitude=AttitudeSolver(RK4AttitudePropagator(0.25)),
        tf=1.1,
    )
    result = simulate(
        satellite,
        environment,
        DynamicsConfig(),
        state,
        solver,
        resultsformat=ResultsFormat(satellite_position=True, satellite_velocity=True),
    )
    samples = result.satellites["sat_000"]
    np.testing.assert_allclose(samples.times_s, [0.0, 0.25, 0.5, 0.75, 1.0])
    np.testing.assert_allclose(
        samples.fields["satellite_attitude"][-1],
        [np.cos(0.05), 0.0, 0.0, -np.sin(0.05)],
        atol=1e-8,
    )
    assert samples.fields["satellite_position"][-1, 1] > 0
    assert _simulate_uncoupled_loop.nopython_signatures


def test_separate_solver_requires_matching_step_sizes() -> None:
    with pytest.raises(ValueError, match="matching dt"):
        Solver(
            orbital=OrbitalSolver(KeplerianOrbitalPropagator(1.0)),
            attitude=AttitudeSolver(RK4AttitudePropagator(0.5)),
            tf=10.0,
        )


def test_separate_simulation_samples_sensors_inside_compiled_loop() -> None:
    identity = np.array([1.0, 0.0, 0.0, 0.0])
    gyro = Gyroscope(
        np.zeros(3),
        identity,
        identity,
        10.0,
        np.eye(3) * 1e-12,
        np.zeros(3),
    )
    satellite = Satellite(
        SatelliteGeometry(10.0, np.eye(3)),
        ADCSSubsystem(sensors=[gyro], N=2),
    )
    state = State(
        AttitudeState(identity, np.array([0.0, 0.0, 0.1])),
        OrbitalState.from_cartesian([7e6, 0, 0], [0, 7500, 0], 2451545.0),
    )
    result = simulate(
        satellite,
        Environment(),
        DynamicsConfig(),
        state,
        Solver(
            orbital=OrbitalSolver(KeplerianOrbitalPropagator(0.25)),
            attitude=AttitudeSolver(RK4AttitudePropagator(0.25)),
            tf=0.75,
        ),
        resultsformat=ResultsFormat(gyroscope_reading=True),
        seed=7,
    )
    readings = result.satellites["sat_000"].fields["gyroscope_reading"]
    assert np.isfinite(readings[0]).all()
    assert np.isnan(readings[1]).all()
    assert np.isfinite(readings[2]).all()


def test_separate_simulation_updates_estimator_inside_compiled_loop() -> None:
    identity = np.array([1.0, 0.0, 0.0, 0.0])
    gyro = Gyroscope(
        np.zeros(3),
        identity,
        identity,
        10.0,
        np.eye(3) * 1e-8,
        np.zeros(3),
    )
    estimator = AttitudeMEKF(identity, np.array([0.1, 0.1, 0.1]), np.eye(6) * 0.1, 1e-8)
    satellite = Satellite(
        SatelliteGeometry(10.0, np.eye(3)),
        ADCSSubsystem(sensors=[gyro], estimator=estimator),
    )
    state = State(
        AttitudeState(identity, np.array([0.0, 0.0, 0.1])),
        OrbitalState.from_cartesian([7e6, 0, 0], [0, 7500, 0], 2451545.0),
    )
    result = simulate(
        satellite,
        Environment(),
        DynamicsConfig(),
        state,
        Solver(
            orbital=OrbitalSolver(KeplerianOrbitalPropagator(0.25)),
            attitude=AttitudeSolver(RK4AttitudePropagator(0.25)),
            tf=0.5,
        ),
        resultsformat=ResultsFormat(estimated_attitude=True, estimated_rate=True),
    )
    fields = result.satellites["sat_000"].fields
    assert np.isfinite(fields["estimated_attitude"]).all()
    assert np.isfinite(fields["estimated_rate"]).all()


def test_benchmark_progress_bar_covers_all_steps(
    capfd: pytest.CaptureFixture[str],
) -> None:
    from GenADCS.examples.benchmarks.keplerian_solver_rk4 import main

    result = main(steps=8)
    assert len(result.satellites["sat_000"].times_s) == 1
    progress_output = capfd.readouterr().err
    assert "Running Python (Numba)" in progress_output
    assert "8/8" in progress_output


def test_separate_simulation_updates_augmented_estimator() -> None:
    from GenADCS.backends.python.hardware.ADCS_subsystem.estimator import (
        AugmentedAttitudeMEKF,
    )

    identity = np.array([1.0, 0.0, 0.0, 0.0])
    gyro = Gyroscope(
        np.zeros(3),
        identity,
        identity,
        10.0,
        np.eye(3) * 1e-8,
        np.array([0.05, -0.03, 0.02]),
        estimate_bias=True,
    )
    estimator = AugmentedAttitudeMEKF(
        identity,
        np.array([0.2, 0.2, 0.2]),
        np.eye(9) * 0.1,
        1e-8,
    )
    satellite = Satellite(
        SatelliteGeometry(10.0, np.eye(3)),
        ADCSSubsystem(sensors=[gyro], estimator=estimator, N=1),
    )
    state = State(
        AttitudeState(identity, np.array([0.0, 0.0, 0.1])),
        OrbitalState.from_cartesian([7e6, 0, 0], [0, 7500, 0], 2451545.0),
    )
    result = simulate(
        satellite,
        Environment(),
        DynamicsConfig(),
        state,
        Solver(
            orbital=OrbitalSolver(KeplerianOrbitalPropagator(0.25)),
            attitude=AttitudeSolver(RK4AttitudePropagator(0.25)),
            tf=0.5,
        ),
        resultsformat=ResultsFormat(
            estimated_attitude=True,
            estimated_rate=True,
            estimated_sensor_biases=True,
        ),
        seed=7,
    )
    fields = result.satellites["sat_000"].fields
    assert np.isfinite(fields["estimated_attitude"]).all()
    assert np.isfinite(fields["estimated_rate"]).all()
    assert np.isfinite(fields["estimated_sensor_biases"]).all()
    assert not np.allclose(fields["estimated_rate"][-1], [0.2, 0.2, 0.2])
    assert not np.allclose(fields["estimated_sensor_biases"][-1], [0.0, 0.0, 0.0])


def test_separate_simulation_commands_controller_at_step_zero() -> None:
    """The first ADCS period is driven by the control law at the initial state."""
    dt, n_adcs, kp, wheel_inertia = 0.05, 4, 0.5, 1e-3
    inertia = np.diag([0.15, 0.12, 0.08])
    q0 = np.array([np.cos(0.3), 0.6 * np.sin(0.3), 0.8 * np.sin(0.3), 0.0])
    controller = AttitudeController(
        feedback=MRPFeedbackLinearized(kp=kp, kd=1.4),
        feedforward=Passthrough(),
        allocator=L2Allocator(),
        desaturation=NoDesaturation(),
    )
    hold = ADCSMode("hold", goal=QuaternionGoal([1.0, 0.0, 0.0, 0.0]), controller=controller)
    satellite = Satellite(
        SatelliteGeometry(12.0, inertia),
        ADCSSubsystem(
            reaction_wheels=[ReactionWheel((0, 0, 0), tuple(a), wheel_inertia, 0.2, 1.0) for a in np.eye(3)],
            N=n_adcs,
            state_machine=ADCSStateMachine(initial="hold", modes=[hold]),
        ),
    )
    state = State(
        AttitudeState(q0, np.zeros(3)),
        OrbitalState.from_cartesian([6_878_137.0, 0, 0], [0, 7612.6, 0], 2461000.5),
        internal=WheelMomentumState(wheel_momentum=np.zeros(3)),
    )
    result = simulate(
        satellite,
        Environment(),
        DynamicsConfig(forces=[], torques=[]),
        state,
        Solver(
            orbital=OrbitalSolver(KeplerianOrbitalPropagator(dt)),
            attitude=AttitudeSolver(RK4AttitudePropagator(dt)),
            tf=2 * n_adcs * dt,
        ),
        resultsformat=ResultsFormat(satellite_rate=True, commanded_wheel_torque=True),
    )
    fields = result.satellites["sat_000"].fields

    # Hand-evaluated MRP feedback-linearized law (docs) at w = w_d = 0 and
    # sigma_d = 0: tau_c = J_bus nu with nu = 4 B(sigma)^-1 (-K_P sigma).
    sigma = -q0[1:] / (1.0 + q0[0])
    s2 = sigma @ sigma
    cross = np.array(
        [[0.0, -sigma[2], sigma[1]], [sigma[2], 0.0, -sigma[0]], [-sigma[1], sigma[0], 0.0]]
    )
    b_matrix = (1.0 - s2) * np.eye(3) + 2.0 * cross + 2.0 * np.outer(sigma, sigma)
    nu = 4.0 * (b_matrix.T / (1.0 + s2) ** 2) @ (-kp * sigma)
    tau_c = (inertia - wheel_inertia * np.eye(3)) @ nu

    # Orthogonal unit wheels: the L2 allocation is tau_c itself.
    np.testing.assert_allclose(fields["commanded_wheel_torque"][0], tau_c, rtol=1e-12, atol=1e-15)
    # Total momentum stays zero, so w x H = 0 and the bus accelerates at
    # exactly nu over the first ADCS period.
    np.testing.assert_allclose(fields["satellite_rate"][n_adcs], nu * n_adcs * dt, rtol=1e-9, atol=1e-15)
