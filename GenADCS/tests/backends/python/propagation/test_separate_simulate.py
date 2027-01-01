import numpy as np
import pytest

from GenADCS.backends.python import simulate
from GenADCS.backends.python.config import DynamicsConfig
from GenADCS.backends.python.dynamics import (
    StaticGravityGradientModel,
    ZonalForceModel,
)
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
    Thruster,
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
from GenADCS.backends.python.propagation.uncoupled import (
    _kepler_rk4_att_chunk,  # pyright: ignore[reportPrivateUsage] -- chunk kernel under test.
)
from GenADCS.backends.python.solver import AttitudeSolver, OrbitalSolver, Solver
from GenADCS.backends.python.state import (
    AttitudeState,
    OrbitalState,
    State,
    WheelMomentumState,
)

# Some runs here end between recorded rows. The tf-grid warning itself is
# tested in tests/conformance/propagation/test_tf_record_grid_warning.py.
pytestmark = pytest.mark.filterwarnings("ignore:Solver tf = .* recording interval:UserWarning")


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
    if hasattr(_kepler_rk4_att_chunk, "nopython_signatures"):
        assert _kepler_rk4_att_chunk.nopython_signatures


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
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import GenADCS.examples.other.benchmarks.keplerian_solver_rk4 as bench

    monkeypatch.setattr(bench, "backend", "python")
    result = bench.main(steps=8)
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


# Split-solver accuracy case: a rigid body under gravity-gradient torque on an
# eccentric two-body orbit for 2400 s. The reference end state comes from scipy
# DOP853 on one coupled ODE written below with direction-cosine kinematics; it
# shares no code with GenADCS. The C++ and Rust split-solver tests pin the same
# reference numbers.
_SPLIT_MU = 3.986004415e14  # Earth(): TT-compatible GM, IERS Conventions (2010)
_SPLIT_INERTIA = np.diag([12.0, 15.0, 20.0])
_SPLIT_POSITION = np.array([6.9e6, 0.0, 0.0])
_SPLIT_VELOCITY = np.array([0.0, 5.9e3, 5.2e3])
_SPLIT_RATE = np.array([0.002, -0.003, 0.004])
_SPLIT_TF = 2400.0
_SPLIT_Q_REF = np.array(
    [
        0.8749667825854697,
        -0.056611947841124055,
        -0.43133870944669084,
        0.21254442939416113,
    ]
)
_SPLIT_RATE_REF = np.array(
    [-0.0024617810353948616, -0.002437060392385567, 0.004064426712534823]
)


def _cross_matrix(vector: np.ndarray) -> np.ndarray:
    x, y, z = vector
    return np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])


def _split_reference_end_state() -> tuple[np.ndarray, np.ndarray]:
    """Return the body-from-inertial matrix and body rate at ``_SPLIT_TF``."""
    from scipy.integrate import solve_ivp

    def derivative(_time: float, y: np.ndarray) -> np.ndarray:
        body_from_inertial = y[:9].reshape(3, 3)
        rate, position, velocity = y[9:12], y[12:15], y[15:18]
        radius = np.linalg.norm(position)
        radial_b = body_from_inertial @ position
        torque = (
            3.0 * _SPLIT_MU / radius**5 * np.cross(radial_b, _SPLIT_INERTIA @ radial_b)
        )
        rate_dot = np.linalg.solve(
            _SPLIT_INERTIA, torque - np.cross(rate, _SPLIT_INERTIA @ rate)
        )
        return np.concatenate(
            [
                (-_cross_matrix(rate) @ body_from_inertial).ravel(),
                rate_dot,
                velocity,
                -_SPLIT_MU * position / radius**3,
            ]
        )

    solution = solve_ivp(
        derivative,
        (0.0, _SPLIT_TF),
        np.concatenate(
            [np.eye(3).ravel(), _SPLIT_RATE, _SPLIT_POSITION, _SPLIT_VELOCITY]
        ),
        method="DOP853",
        rtol=1e-13,
        atol=1e-13,
    )
    return solution.y[:9, -1].reshape(3, 3), solution.y[9:12, -1]


def _split_end_state(dt: float) -> tuple[np.ndarray, np.ndarray]:
    environment = Environment()
    assert environment.planetary_body.gravitational_parameter == _SPLIT_MU
    geometry = SatelliteGeometry(10.0, _SPLIT_INERTIA)
    result = simulate(
        Satellite(geometry),
        environment,
        DynamicsConfig(torques=[StaticGravityGradientModel(geometry)]),
        State(
            AttitudeState(np.array([1.0, 0.0, 0.0, 0.0]), _SPLIT_RATE),
            OrbitalState.from_cartesian(_SPLIT_POSITION, _SPLIT_VELOCITY, 2461000.5),
        ),
        Solver(
            orbital=OrbitalSolver(KeplerianOrbitalPropagator(dt)),
            attitude=AttitudeSolver(RK4AttitudePropagator(dt)),
            tf=_SPLIT_TF,
        ),
        resultsformat=ResultsFormat(),
    )
    samples = result.satellites["sat_000"]
    assert samples.times_s[-1] == pytest.approx(_SPLIT_TF)
    return (
        samples.fields["satellite_attitude"][-1],
        samples.fields["satellite_rate"][-1],
    )


def _attitude_error_rad(q: np.ndarray, q_ref: np.ndarray) -> float:
    chord = min(np.linalg.norm(q - q_ref), np.linalg.norm(q + q_ref))
    return 4.0 * np.arcsin(0.5 * chord)


def test_split_reference_numbers_match_scipy_dop853() -> None:
    body_from_inertial, rate = _split_reference_end_state()
    # Body-from-inertial quaternion [w, x, y, z] of the reference matrix.
    w = 0.5 * np.sqrt(1.0 + np.trace(body_from_inertial))
    vector = np.array(
        [
            body_from_inertial[2, 1] - body_from_inertial[1, 2],
            body_from_inertial[0, 2] - body_from_inertial[2, 0],
            body_from_inertial[1, 0] - body_from_inertial[0, 1],
        ]
    ) / (4.0 * w)
    np.testing.assert_allclose(np.concatenate([[w], vector]), _SPLIT_Q_REF, atol=1e-10)
    np.testing.assert_allclose(rate, _SPLIT_RATE_REF, atol=1e-13)


def test_split_rk4_attitude_is_fourth_order_under_gravity_gradient() -> None:
    q_coarse, _rate_coarse = _split_end_state(40.0)
    q_fine, rate_fine = _split_end_state(20.0)
    coarse = _attitude_error_rad(q_coarse, _SPLIT_Q_REF)
    fine = _attitude_error_rad(q_fine, _SPLIT_Q_REF)
    # Halving dt must cut the error about 16 times. With the orbit frozen
    # across the stages the scheme is first order: 2.8e-4 rad at dt = 20 s
    # here, 2.5 times less than at dt = 40 s.
    assert fine < 1e-6, (coarse, fine)
    assert 3.8 <= np.log2(coarse / fine) <= 4.2, (coarse, fine)
    assert np.linalg.norm(rate_fine - _SPLIT_RATE_REF) < 1e-9


def _circular_split_case(forces=(), torques=(), thrusters=()):
    environment = Environment()
    mu = environment.planetary_body.gravitational_parameter
    radius, inclination = 6_878_137.0, 0.9
    speed = np.sqrt(mu / radius)
    state = State(
        AttitudeState(np.array([1.0, 0.0, 0.0, 0.0]), np.array([0.001, -0.002, 0.003])),
        OrbitalState.from_cartesian(
            [radius, 0.0, 0.0],
            [0.0, speed * np.cos(inclination), speed * np.sin(inclination)],
            2461000.5,
        ),
    )
    geometry = SatelliteGeometry(12.0, np.diag((0.13, 0.10, 0.05)))
    satellite = Satellite(geometry, adcs=ADCSSubsystem(thrusters=list(thrusters)))
    dynamics = DynamicsConfig(
        forces=[make(geometry, environment) for make in forces],
        torques=[make(geometry) for make in torques],
    )
    solver = Solver(
        orbital=OrbitalSolver(KeplerianOrbitalPropagator(1.0)),
        attitude=AttitudeSolver(RK4AttitudePropagator(1.0)),
        tf=600.0,
        progress=False,
    )
    angle = np.sqrt(mu / radius**3) * 600.0
    expected = radius * np.array(
        [
            np.cos(angle),
            np.sin(angle) * np.cos(inclination),
            np.sin(angle) * np.sin(inclination),
        ]
    )

    def run():
        return simulate(
            satellite,
            environment,
            dynamics,
            state,
            solver,
            resultsformat=ResultsFormat(satellite_position=True),
        ).satellites["sat_000"]

    return run, expected


def _burn(thrust: float, enabled: bool) -> Thruster:
    return Thruster(
        position=(0.0, 0.0, 0.0),
        orientation=(1.0, 0.0, 0.0),
        thrust=thrust,
        isp=220.0,
        enabled=enabled,
    )


@pytest.mark.parametrize(
    ("kwargs", "dropped"),
    [
        (
            {"forces": [lambda g, e: ZonalForceModel(g, e, degrees=(2,))]},
            "zonal gravity terms",
        ),
        ({"thrusters": [_burn(0.5, True)]}, "thruster thrust"),
        ({"thrusters": [_burn(0.5, False)]}, "thruster thrust"),
    ],
)
def test_split_solver_rejects_orbit_forces_and_thrust(kwargs, dropped) -> None:
    # The split solver steps a two-body Keplerian orbit and cannot apply a
    # force, so it must refuse instead of dropping the force silently.
    run, _expected = _circular_split_case(**kwargs)
    with pytest.raises(ValueError, match=f"cannot apply {dropped}"):
        run()


@pytest.mark.parametrize(
    "kwargs",
    [
        {},
        {"torques": [StaticGravityGradientModel]},
        {"forces": [lambda g, e: ZonalForceModel(g, e, degrees=())]},
        {"thrusters": [_burn(0.0, True)]},
    ],
)
def test_split_solver_without_orbit_forces_flies_the_two_body_orbit(kwargs) -> None:
    # Closed-form circular two-body orbit:
    # r(t) = r0 (cos nt, sin nt cos i, sin nt sin i), n = sqrt(mu / r0^3).
    run, expected = _circular_split_case(**kwargs)
    result = run()
    assert result.times_s[-1] == 600.0
    np.testing.assert_allclose(
        result.satellite_position[-1], expected, rtol=0.0, atol=1e-4
    )
