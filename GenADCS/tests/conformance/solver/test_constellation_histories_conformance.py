"""Estimator rows follow sensor ticks and commands hold between ticks."""

import numpy as np
import pytest

from GenADCS import (
    ADCSSubsystem,
    AttitudeState,
    CoupledRK4Propagator,
    CoupledSolver,
    DynamicsConfig,
    Environment,
    OrbitalState,
    ResultsFormat,
    Satellite,
    SatelliteGeometry,
    State,
    WheelMomentumState,
    simulate,
    simulate_constellation,
)
from GenADCS.backends.python.hardware import (
    ADCSMode,
    ADCSStateMachine,
    AttitudeController,
    QuaternionPD,
    ReactionWheel,
)
from GenADCS.backends.python.hardware.ADCS_subsystem.estimator import AttitudeMEKF
from GenADCS.backends.python.hardware.ADCS_subsystem.goals import AngularRateGoal
from GenADCS.backends.python.hardware.ADCS_subsystem.sensors import Gyroscope


def _scenario(every):
    q = np.array([1.0, 0.0, 0.0, 0.0])
    w = np.array([0.0, 0.0, 0.03])
    mode = ADCSMode(
        "track",
        goal=AngularRateGoal(np.zeros(3)),
        controller=AttitudeController(feedback=QuaternionPD(kp=0.1, kd=0.025)),
    )
    adcs = ADCSSubsystem(
        N=every,
        reaction_wheels=[
            ReactionWheel((0.0, 0.0, 0.0), (0.0, 0.0, 1.0), 0.001, 0.004, 0.01)
        ],
        sensors=[Gyroscope(np.zeros(3), q, q, 10.0, 4e-6 * np.eye(3), np.zeros(3))],
        estimator=AttitudeMEKF(q, w, np.eye(6) * 1e-5, 0.0),
        state_machine=ADCSStateMachine(initial="track", modes=[mode]),
    )
    sat = Satellite(SatelliteGeometry(4.0, np.diag([0.08, 0.09, 0.1])), adcs=adcs)
    states = [
        State(
            AttitudeState(q, w),
            OrbitalState.from_cartesian([r, 0.0, 0.0], [0.0, 7500.0, 0.0], 2451545.0),
            WheelMomentumState(wheel_momentum=np.zeros(1)),
        )
        for r in (7000000.0, 7000100.0)
    ]
    return sat, states


@pytest.mark.parametrize("backend", ["Python", "C", "Rust"])
def test_constellation_records_member_histories(backend):
    satellite, states = _scenario(2)
    solver = CoupledSolver(CoupledRK4Propagator(0.25), tf=1.125, progress=False)
    fmt = ResultsFormat(
        estimated_rate=True,
        estimated_covariance=True,
        gyroscope_reading=True,
        reference_torque=True,
        commanded_wheel_torque=True,
    )
    result = simulate_constellation(
        satellite,
        Environment(),
        DynamicsConfig(),
        states,
        solver,
        resultsformat=fmt,
        seed=17,
        backend=backend,
    )
    assert len(result.satellites) == 2
    for member in result.satellites.values():
        np.testing.assert_array_equal(member.times_s, np.arange(5) * 0.25)
        fields = member.fields
        # With zero elapsed time the first gyro update has scalar gain P/(P+R).
        prior = np.array([0.0, 0.0, 0.03])
        rate = prior + (5.0 / 7.0) * (fields["gyroscope_reading"][0] - prior)
        np.testing.assert_allclose(
            fields["estimated_rate"][0], rate, rtol=0, atol=1e-12
        )
        covariance = fields["estimated_covariance"][0].reshape(6, 6)
        np.testing.assert_allclose(
            covariance[3:, 3:], np.eye(3) * 20e-6 / 7, atol=1e-14
        )
        for name in ("estimated_rate", "estimated_covariance"):
            assert np.isnan(fields[name][1::2]).all()
            assert np.isfinite(fields[name][::2]).all()
        torque = fields["reference_torque"]
        assert abs(torque[0, 2]) > 1e-5
        np.testing.assert_array_equal(torque[1::2], torque[:-1:2])
        np.testing.assert_allclose(
            fields["commanded_wheel_torque"][:, 0], torque[:, 2], rtol=0, atol=1e-12
        )


@pytest.mark.parametrize("progress", [False, True])
@pytest.mark.parametrize("backend", ["Python", "C", "Rust"])
def test_constellation_samples_each_member_on_its_own_grid(progress, backend):
    sat, states = _scenario(2)
    other, _ = _scenario(3)
    solver = CoupledSolver(
        CoupledRK4Propagator(0.25), tf=3.125, progress=progress, progress_chunk_steps=3
    )
    names = (
        "estimated_attitude",
        "estimated_rate",
        "estimated_rate_covariance",
        "estimated_covariance",
        "goal_rate",
        "reference_torque",
        "commanded_wheel_torque",
        "gyroscope_reading",
    )
    fmt = ResultsFormat(N=3, **dict.fromkeys(names, True))
    satellites = [sat, other]
    env, dyn = Environment(), DynamicsConfig()
    pair = simulate_constellation(
        satellites,
        env,
        dyn,
        states,
        solver,
        backend=backend,
        resultsformat=fmt,
        seed=17,
    )
    for i, satellite in enumerate(satellites):
        seed = (17 + i * 0x9E3779B97F4A7C15) & 0xFFFF_FFFF_FFFF_FFFF
        expected = simulate(
            satellite,
            env,
            dyn,
            states[i],
            solver,
            backend=backend,
            resultsformat=fmt,
            seed=seed,
        ).satellites["sat_000"]
        actual = pair.satellites[f"sat_{i:03d}"]
        np.testing.assert_array_equal(actual.times_s, expected.times_s)
        for name in names:
            assert np.isfinite(expected.fields[name]).any(), name
            np.testing.assert_allclose(
                actual.fields[name],
                expected.fields[name],
                rtol=0,
                atol=1e-13,
                err_msg=name,
            )


@pytest.mark.parametrize("backend", ["Python", "C", "Rust"])
def test_constellation_mixes_members_of_different_layouts(backend):
    # One member runs a one-mode state machine with an estimator; the other
    # has neither, so their runtimes differ in type. Each must match its own
    # single-satellite run.
    sat, states = _scenario(2)
    q = np.array([1.0, 0.0, 0.0, 0.0])
    plain = Satellite(
        SatelliteGeometry(3.0, np.diag([0.05, 0.06, 0.07])),
        adcs=ADCSSubsystem(N=3, sensors=[Gyroscope(np.zeros(3), q, q, 10.0, 4e-6 * np.eye(3), np.zeros(3))]),
    )
    states[1] = State(states[1].attitude, states[1].orbit)
    satellites = [sat, plain]
    solver = CoupledSolver(CoupledRK4Propagator(0.25), tf=2.125, progress=False)
    fmt = ResultsFormat(satellite_attitude=True, satellite_rate=True, gyroscope_reading=True)
    env, dyn = Environment(), DynamicsConfig()
    pair = simulate_constellation(
        satellites, env, dyn, states, solver, backend=backend, resultsformat=fmt, seed=5
    )
    for i, satellite in enumerate(satellites):
        seed = (5 + i * 0x9E3779B97F4A7C15) & 0xFFFF_FFFF_FFFF_FFFF
        expected = simulate(
            satellite, env, dyn, states[i], solver, backend=backend, resultsformat=fmt, seed=seed
        ).satellites["sat_000"]
        actual = pair.satellites[f"sat_{i:03d}"]
        np.testing.assert_array_equal(actual.times_s, expected.times_s)
        for name in ("satellite_attitude", "satellite_rate", "gyroscope_reading"):
            assert np.isfinite(expected.fields[name]).any(), name
            np.testing.assert_allclose(
                actual.fields[name], expected.fields[name], rtol=0, atol=1e-13, err_msg=name
            )


@pytest.mark.parametrize("backend", ["Python", "C", "Rust"])
def test_solver_dynamics_must_match_every_member(backend):
    from GenADCS import Solver
    from GenADCS.backends.python.dynamics import ConstantTorqueModel

    satellite, states = _scenario(2)
    dynamics = DynamicsConfig(torques=[ConstantTorqueModel([0.0, 0.0, 1e-6])])
    solver = Solver(
        dynamics=dynamics,
        coupled=CoupledSolver(CoupledRK4Propagator(0.25), tf=1.0, progress=False),
    )
    with pytest.raises(ValueError, match="Solver.dynamics"):
        simulate_constellation(
            satellite, Environment(), [dynamics, DynamicsConfig()], states, solver,
            backend=backend,
        )


@pytest.mark.parametrize("backend", ["Python", "C", "Rust"])
def test_constellation_requires_matching_members_and_epoch(backend):
    satellite, states = _scenario(1)
    environment = Environment()
    dynamics = DynamicsConfig()
    solver = CoupledSolver(CoupledRK4Propagator(0.25), tf=1.0, progress=False)
    with pytest.raises(ValueError, match="expected 2 satellites to match states"):
        simulate_constellation([satellite], environment, dynamics, states, solver, backend=backend)
    with pytest.raises(ValueError, match="expected 2 dynamics configs to match states"):
        simulate_constellation(satellite, environment, [dynamics], states, solver, backend=backend)
    states[1].orbit = OrbitalState.from_cartesian(
        [7e6, 0.0, 0.0], [0.0, 7500.0, 0.0], 2451546.0
    )
    with pytest.raises(ValueError, match="same julian_date .*sat 1 differs"):
        simulate_constellation(satellite, environment, dynamics, states, solver, backend=backend)
