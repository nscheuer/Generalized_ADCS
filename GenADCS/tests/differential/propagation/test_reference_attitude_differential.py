import importlib
import numpy as np
import pytest


def _quat_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ]
    )


def _quat_conj(q: np.ndarray) -> np.ndarray:
    return np.array([q[0], -q[1], -q[2], -q[3]])


def _omega_from_finite_diff(q_prev: np.ndarray, q_curr: np.ndarray, q_next: np.ndarray, dt: float) -> np.ndarray:
    if np.dot(q_prev, q_curr) < 0.0:
        q_prev = -q_prev
    if np.dot(q_next, q_curr) < 0.0:
        q_next = -q_next
    dq_dt = (q_next - q_prev) / (2.0 * dt)
    omega_quat = -2.0 * _quat_mul(dq_dt, _quat_conj(q_curr))
    return omega_quat[1:4]


def _run_reference_attitude(backend_name: str, mode: str) -> tuple[np.ndarray, np.ndarray]:
    simulate_mod = importlib.import_module(f"GenADCS.backends.{backend_name}.simulate")
    config_mod = importlib.import_module(f"GenADCS.backends.{backend_name}.config")
    env_mod = importlib.import_module(f"GenADCS.backends.{backend_name}.environment")
    hw_mod = importlib.import_module(f"GenADCS.backends.{backend_name}.hardware")
    prop_mod = importlib.import_module(f"GenADCS.backends.{backend_name}.propagation")
    solver_mod = importlib.import_module(f"GenADCS.backends.{backend_name}.solver")
    state_mod = importlib.import_module(f"GenADCS.backends.{backend_name}.state")

    environment = env_mod.Environment(ephemeris=env_mod.DE421()) if mode == "sun" else env_mod.Environment()
    mu = environment.planetary_body.gravitational_parameter
    radius = 7_000_000.0
    speed = np.sqrt(mu / radius)
    # Inclined orbit so all 3 axes have non-trivial motion
    vel = np.array([0.0, speed * np.cos(0.6), speed * np.sin(0.6)])
    state = state_mod.State(
        state_mod.AttitudeState(np.array([1.0, 0.0, 0.0, 0.0]), np.zeros(3)),
        state_mod.OrbitalState.from_cartesian([radius, 0.0, 0.0], vel, 2451545.0),
    )
    satellite = hw_mod.Satellite(hw_mod.SatelliteGeometry(10.0, np.eye(3)))
    dt = 0.5
    result = simulate_mod.simulate(
        satellite,
        environment,
        config_mod.DynamicsConfig(),
        state,
        solver_mod.Solver(
            orbital=solver_mod.OrbitalSolver(prop_mod.KeplerianOrbitalPropagator(dt)),
            attitude=solver_mod.AttitudeSolver(prop_mod.ReferenceAttitudePropagator(dt, mode)),
            tf=2.0,
        ),
    )
    sat = result.satellites["sat_000"]
    return sat.fields["satellite_attitude"], sat.fields["satellite_rate"]


@pytest.mark.parametrize("mode", ["nadir", "along-track", "sun"])
@pytest.mark.parametrize("backend_name", ["python", "cpp", "rust"])
def test_reference_attitude_body_rate_matches_finite_diff(backend_name: str, mode: str) -> None:
    dt = 0.5
    q, omega = _run_reference_attitude(backend_name, mode)
    idx = 2  # midpoint t = 1.0 s
    omega_fd = _omega_from_finite_diff(q[idx - 1], q[idx], q[idx + 1], dt)
    np.testing.assert_allclose(omega[idx], omega_fd, atol=1e-6, rtol=1e-4)


@pytest.mark.parametrize("mode", ["nadir", "along-track", "sun"])
def test_reference_attitude_cross_backend_agreement(mode: str) -> None:
    q_py, w_py = _run_reference_attitude("python", mode)
    for backend_name in ("cpp", "rust"):
        q_b, w_b = _run_reference_attitude(backend_name, mode)
        for i in range(len(q_py)):
            sign = -1.0 if np.dot(q_py[i], q_b[i]) < 0.0 else 1.0
            np.testing.assert_allclose(q_py[i], sign * q_b[i], atol=1e-11)
        np.testing.assert_allclose(w_py, w_b, atol=1e-11)
