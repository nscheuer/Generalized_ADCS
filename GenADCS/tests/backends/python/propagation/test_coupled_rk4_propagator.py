import numpy as np
import pytest

from GenADCS.backends.python.config import DynamicsConfig
from GenADCS.backends.python.environment import Environment
from GenADCS.backends.python.hardware import Satellite, SatelliteGeometry
from GenADCS.backends.python.propagation import CoupledRK4Propagator
from GenADCS.backends.python.propagation.coupled_propagators.coupled_rk4_propagator import (
    _rk4_step,
)
from GenADCS.backends.python.state import AttitudeState, OrbitalState, State


def test_coupled_rk4_step_rotates_and_advances_orbit() -> None:
    environment = Environment()
    mu = environment.planetary_body.gravitational_parameter
    radius = 7_000_000.0
    speed = np.sqrt(mu / radius)
    state = State(
        AttitudeState(np.array([1.0, 0.0, 0.0, 0.0]), np.array([0.0, 0.0, 0.1])),
        OrbitalState.from_cartesian([radius, 0.0, 0.0], [0.0, speed, 0.0], 2451545.0),
    )
    satellite = Satellite(SatelliteGeometry(10.0, np.eye(3)))
    next_state = CoupledRK4Propagator(1.0).step(
        state, satellite, environment, DynamicsConfig()
    )
    np.testing.assert_allclose(
        next_state.attitude.quaternion_array,
        [np.cos(0.05), 0.0, 0.0, -np.sin(0.05)],
        atol=1e-8,
    )
    np.testing.assert_allclose(next_state.attitude.rates, [0.0, 0.0, 0.1], atol=1e-12)
    assert next_state.orbit.position[1] > 0.0
    assert next_state.orbit.julian_date == pytest.approx(2451545.0 + 1.0 / 86400.0)
    if hasattr(_rk4_step, "nopython_signatures"):
        assert _rk4_step.nopython_signatures


def test_coupled_rk4_integrate_short_horizon_and_validation() -> None:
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
    times, states = CoupledRK4Propagator(0.25).integrate(
        state, satellite, environment, DynamicsConfig(), tf=1.1, record_every=3
    )
    np.testing.assert_allclose(times, [0.0, 0.75, 1.1])
    np.testing.assert_allclose(
        states[-1, :4], [np.cos(0.055), 0.0, 0.0, -np.sin(0.055)], atol=1e-9
    )
    assert states[-1, 8] > 0.0

    with pytest.raises(ValueError, match="dt must be finite and positive"):
        CoupledRK4Propagator(0.0)
    with pytest.raises(ValueError, match="nonnegative"):
        CoupledRK4Propagator(0.25).integrate(
            state, satellite, environment, DynamicsConfig(), tf=-0.1
        )


def test_saturated_wheel_conserves_angular_momentum_and_allows_desaturation() -> None:
    from GenADCS.backends.python.propagation.coupled_propagators._coupled_dynamics import (
        _derivative,
        _prepare,
    )

    inertia = np.diag((2.0, 3.0, 4.0))
    wheel_axis = np.array([0.0, 0.0, 1.0])
    wheel_j = 0.1
    max_h = 0.5
    # Test directly with a prepared runtime: wheel at +max_h, command = -0.1
    # (trying to spin wheel further past +max_h).
    geometry = SatelliteGeometry(10.0, inertia)
    satellite = Satellite(geometry=geometry)
    runtime = _prepare(satellite, Environment(), DynamicsConfig())
    runtime = runtime._replace(
        wheel_axes=wheel_axis.reshape(1, 3),
        wheel_inertias=np.array([wheel_j]),
        inverse_bus_inertia=np.linalg.inv(inertia - wheel_j * np.outer(wheel_axis, wheel_axis)),
        wheel_commands=np.array([-0.1]),
        wheel_max_momentum=np.array([max_h]),
    )
    y = np.array(
        [1.0, 0.0, 0.0, 0.0, 0.1, -0.05, 0.2, 7e6, 0.0, 0.0, 0.0, 7500.0, 0.0, max_h]
    )
    dy = _derivative(y, 2460000.5, runtime)
    assert dy[13] == 0.0
    omega = y[4:7]
    h_tot = inertia @ omega + wheel_axis * y[13]
    h_dot = inertia @ dy[4:7] + np.cross(omega, h_tot)
    np.testing.assert_allclose(h_dot, np.zeros(3), atol=1e-14)

    # Reverse command (+0.1) desaturates the wheel while conserving H.
    runtime_desat = runtime._replace(wheel_commands=np.array([0.1]))
    dy_desat = _derivative(y, 2460000.5, runtime_desat)
    assert dy_desat[13] < 0.0
    h_dot_desat = inertia @ dy_desat[4:7] + wheel_axis * dy_desat[13] + np.cross(omega, h_tot)
    np.testing.assert_allclose(h_dot_desat, np.zeros(3), atol=1e-14)


def test_circular_orbit_and_spin_at_every_saved_sample() -> None:
    environment = Environment()
    radius = 7_000_000.0
    n = np.sqrt(environment.planetary_body.gravitational_parameter / radius**3)
    radial = np.array([1.0, 0.0, 0.0])
    tangent = np.array([0.0, 0.8, 0.6])
    spin = np.array([0.0, 0.0, 0.01])
    state = State(
        AttitudeState(np.array([1.0, 0.0, 0.0, 0.0]), spin),
        OrbitalState.from_cartesian(radius * radial, n * radius * tangent, 2451545.0),
    )
    times, rows = CoupledRK4Propagator(2.0).integrate(
        state,
        Satellite(SatelliteGeometry(10.0, np.eye(3))),
        environment,
        DynamicsConfig(),
        tf=600.0,
        record_every=5,
    )
    t = np.arange(0.0, 601.0, 10.0)
    np.testing.assert_array_equal(times, t)
    assert rows.shape == (t.size, 13)
    assert np.isfinite(rows).all()
    c, s = np.cos(n * t)[:, None], np.sin(n * t)[:, None]
    np.testing.assert_allclose(
        rows[:, 7:10], radius * (c * radial + s * tangent), atol=1e-3, rtol=0
    )
    np.testing.assert_allclose(
        rows[:, 10:13], n * radius * (-s * radial + c * tangent), atol=1e-6, rtol=0
    )
    np.testing.assert_allclose(
        rows[:, 4:7], np.tile(spin, (t.size, 1)), atol=1e-14, rtol=0
    )
    expected = np.zeros((t.size, 4))
    expected[:, 0] = np.cos(0.005 * t)
    expected[:, 3] = -np.sin(0.005 * t)
    signs = np.where((rows[:, :4] * expected).sum(axis=1) < 0, -1, 1)
    np.testing.assert_allclose(
        rows[:, :4] * signs[:, None], expected, atol=1e-9, rtol=0
    )


def test_held_disturbances_reach_rk_stages_across_chunks() -> None:
    from GenADCS.backends.python.dynamics import (
        BodyFixedForceModel,
        ConstantTorqueModel,
    )
    from GenADCS.backends.python.helpers.random.philox import standard_normals
    from GenADCS.backends.python.noise import GaussianWhiteNoise

    state = State(
        AttitudeState(np.array([1.0, 0.0, 0.0, 0.0]), np.zeros(3)),
        OrbitalState.from_cartesian([7e6, 0.0, 0.0], [0.0, 7500.0, 0.0], 2451545.0),
    )
    arm = np.array([0.0, 0.1, 0.0])
    force = np.array([1e-4, 0.0, 0.0])
    torque = np.array([1e-6, -2e-6, 0.0])
    dynamics = DynamicsConfig(
        forces=[BodyFixedForceModel(force, arm, GaussianWhiteNoise(1e-5))],
        torques=[
            ConstantTorqueModel(torque),
            ConstantTorqueModel(np.zeros(3), noise=GaussianWhiteNoise(1e-6)),
        ],
    )
    inertia = 0.2
    seed = 17
    times, rows = CoupledRK4Propagator(0.25).integrate(
        state, Satellite(SatelliteGeometry(10.0, inertia * np.eye(3))),
        Environment(), dynamics, tf=1.125, progress=True, progress_chunk_steps=2,
        record_every=2, seed=seed,
    )
    # For spherical inertia, J dw = (T + r x F) dt over each held draw.
    # The noiseless torque still occupies a stream between the two draws.
    expected = [np.zeros(3)]
    for tick, dt in enumerate([0.25, 0.25, 0.25, 0.25, 0.125]):
        f = force + 1e-5 * standard_normals(np.uint64(seed), tick, 0x60000000, 3)
        t = torque + 1e-6 * standard_normals(np.uint64(seed), tick, 0x60000002, 3)
        expected.append(expected[-1] + (t + np.cross(arm, f)) * dt / inertia)
    np.testing.assert_array_equal(times, [0.0, 0.5, 1.0, 1.125])
    np.testing.assert_allclose(rows[:, 4:7], np.array(expected)[[0, 2, 4, 5]], atol=1e-17, rtol=0)


def test_rk4_step_refreshes_stage_parameters_on_reset() -> None:
    from GenADCS.backends.python.dynamics import ConstantTorqueModel

    state = State(
        AttitudeState(np.array([1.0, 0.0, 0.0, 0.0]), np.zeros(3)),
        OrbitalState.from_cartesian([7e6, 0.0, 0.0], [0.0, 7500.0, 0.0], 2451545.0),
    )
    satellite = Satellite(SatelliteGeometry(10.0, np.eye(3)))
    environment = Environment()
    dynamics = DynamicsConfig()
    solver = CoupledRK4Propagator(0.5)
    initial = solver.step(state, satellite, environment, dynamics)
    np.testing.assert_array_equal(initial.attitude.rates, np.zeros(3))
    dynamics.torques.append(ConstantTorqueModel([0.0, 0.0, 2e-5]))
    solver.reset_runtime()
    updated = solver.step(state, satellite, environment, dynamics)
    np.testing.assert_allclose(updated.attitude.rates, [0.0, 0.0, 1e-5], rtol=1e-14)


def test_rk4_stage_tables_follow_dynamics_even_with_sensor_models() -> None:
    from GenADCS.backends.python.environment import DE421, IGRF14, SMADAtmosphere
    from GenADCS.backends.python.propagation.coupled_propagators import (
        coupled_rk4_propagator as rk,
    )

    runtime = rk._prepare(
        Satellite(SatelliteGeometry(10.0, np.eye(3))),
        Environment(
            atmosphere=SMADAtmosphere(), ephemeris=DE421(), magnetic_field=IGRF14()
        ),
        DynamicsConfig(),
    )
    tables = ("atmosphere_log_density", "sw_ap", "ephemeris_data", "magnetic_g")
    stage = rk._stage_runtime(runtime)
    assert runtime.magnetic_g.size and runtime.ephemeris_data.size
    assert all(not hasattr(stage, name) for name in tables)

    # Every consumer on its own must keep the full stage, including torque alone.
    for flag in (
        "drag_force", "drag_torque", "srp_force", "srp_torque", "third_body",
        "residual_dipole",
    ):
        stage = rk._stage_runtime(runtime._replace(**{flag: True}))
        for name in tables:
            assert getattr(stage, name) is getattr(runtime, name), flag


def test_rk4_stage_sees_later_magnetorquer_commands() -> None:
    from GenADCS.backends.python.environment import IGRF14
    from GenADCS.backends.python.hardware import Magnetorquer
    from GenADCS.backends.python.propagation.coupled_propagators import (
        coupled_rk4_propagator as rk,
    )

    field = IGRF14()
    satellite = Satellite(SatelliteGeometry(10.0, np.eye(3)))
    satellite.adcs.magnetorquers = [
        Magnetorquer((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), 1.0)
    ]
    runtime = rk._prepare(satellite, Environment(magnetic_field=field), DynamicsConfig())
    stage = rk._stage_runtime(runtime)
    jd = 2461000.5
    y = np.zeros(13)
    y[0], y[7], y[11] = 1.0, 6_878_137.0, 7600.0
    np.testing.assert_array_equal(rk._derivative(y, jd, stage)[4:7], np.zeros(3))

    # Identity attitude, unit inertia and zero rate give d(omega)/dt = m x B.
    runtime.dipole_commands[0] = 0.3
    expected = np.cross([0.3, 0.0, 0.0], field.field_inertial_tesla(y[7:10], jd))
    assert np.linalg.norm(expected) > 0.0
    np.testing.assert_allclose(rk._derivative(y, jd, stage)[4:7], expected, rtol=1e-12)
