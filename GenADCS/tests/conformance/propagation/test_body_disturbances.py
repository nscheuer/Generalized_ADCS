"""Constant torques and body-fixed (leak) forces through simulate() on every backend.

Every expected value comes from a closed form, not from a backend:

* a constant torque about a principal axis from rest gives J w(t) = T t and a
  rotation angle T t^2 / (2 J) (Euler's equation with w x J w = 0);
* a body-fixed force through the center of mass, on a satellite turning with
  the orbit frame, is a constant LVLH acceleration, whose effect on a circular
  orbit is the Clohessy-Wiltshire constant-thrust solution;
* the noise is a Philox draw held over each plant step, so with an isotropic
  inertia J (w x J w = 0) every step's momentum change is J dw = T_n dt with
  T_n computed here from the separately tested Philox helper.
"""

from importlib import import_module
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from GenADCS import (
    ADCSSubsystem,
    AttitudeSolver,
    AttitudeState,
    CoupledDOP853Propagator,
    CoupledRK4Propagator,
    CoupledSolver,
    DynamicsConfig,
    Earth,
    Environment,
    KeplerianOrbitalPropagator,
    OrbitalSolver,
    OrbitalState,
    ResultsFormat,
    RK4AttitudePropagator,
    Satellite,
    SatelliteGeometry,
    SimulationResult,
    Solver,
    State,
    simulate,
    simulate_constellation,
)
from GenADCS.backends.python.dynamics import BodyFixedForceModel, ConstantTorqueModel
from GenADCS.backends.python.hardware.ADCS_subsystem.sensors import Accelerometer, Gyroscope
from GenADCS.backends.python.helpers.random.philox import standard_normals
from GenADCS.backends.python.noise import GaussianWhiteNoise, Noise

BACKENDS = ("Python", "C", "Rust")
SOLVERS = ("coupled_rk4", "coupled_dop853", "split")
IDENTITY = np.array([1.0, 0.0, 0.0, 0.0])
MU = 3.986004415e14
R0 = 6_878_137.0
STREAM = 0x60000000
FIELDS = dict(
    satellite_position=True, satellite_velocity=True, disturbance_torque=True,
    body_fixed_force=True, body_fixed_torque=True, total_torque=True,
)


def _solver(kind: str, dt: float, tf: float) -> Any:
    if kind == "coupled_rk4":
        return CoupledSolver(CoupledRK4Propagator(dt), tf=tf, progress=False)
    if kind == "coupled_dop853":
        return CoupledSolver(
            CoupledDOP853Propagator(dt, rtol=1e-12, atol=1e-14), tf=tf, progress=False
        )
    return Solver(
        orbital=OrbitalSolver(KeplerianOrbitalPropagator(dt)),
        attitude=AttitudeSolver(RK4AttitudePropagator(dt)),
        tf=tf,
        progress=False,
    )


def _run(backend: str, kind: str, *, inertia: Any, forces=(), torques=(), rate=(0.0, 0.0, 0.0),
         dt: float = 0.5, tf: float = 20.0, n: int = 1, seed: int = 0, sensors=None) -> dict:
    satellite = Satellite(
        SatelliteGeometry(10.0, np.asarray(inertia, dtype=float), []),
        ADCSSubsystem(sensors=sensors or [], N=1),
    )
    speed = np.sqrt(MU / R0)
    state = State(
        AttitudeState(IDENTITY, np.asarray(rate, dtype=float)),
        OrbitalState.from_cartesian((R0, 0.0, 0.0), (0.0, speed, 0.0), 2_461_000.5),
    )
    result = simulate(
        satellite, Environment(planetary_body=Earth()),
        DynamicsConfig(forces=list(forces), torques=list(torques)), state,
        _solver(kind, dt, tf), backend=backend,
        resultsformat=ResultsFormat(N=n, **FIELDS), seed=seed,
    )
    sat = next(iter(result.satellites.values()))
    return {"t": sat.times_s, **sat.fields}


@pytest.mark.parametrize("kind", SOLVERS)
@pytest.mark.parametrize("backend", BACKENDS)
def test_constant_torque_matches_eulers_equation(backend: str, kind: str) -> None:
    torque, j_z = 3e-6, 0.3
    out = _run(backend, kind, inertia=np.diag([0.1, 0.2, j_z]),
               torques=[ConstantTorqueModel([0.0, 0.0, torque])])
    t = out["t"]
    np.testing.assert_allclose(out["satellite_rate"][:, 2], torque * t / j_z, rtol=1e-12, atol=1e-18)
    np.testing.assert_allclose(out["satellite_rate"][:, :2], 0.0, atol=1e-18)
    angle = torque * t**2 / (2.0 * j_z)
    # q_b_from_i of a body turned by +angle about z.
    np.testing.assert_allclose(out["satellite_attitude"][:, 0], np.cos(angle / 2), atol=1e-12)
    np.testing.assert_allclose(out["satellite_attitude"][:, 3], -np.sin(angle / 2), atol=1e-12)
    np.testing.assert_array_equal(out["disturbance_torque"], np.tile([0.0, 0.0, torque], (t.size, 1)))
    np.testing.assert_allclose(out["total_torque"][:, 2], torque, rtol=1e-12)


@pytest.mark.parametrize("kind", ("coupled_rk4", "coupled_dop853"))
@pytest.mark.parametrize("backend", BACKENDS)
def test_leak_force_matches_clohessy_wiltshire(backend: str, kind: str) -> None:
    """Constant LVLH thrust on a circular orbit, difference of two runs.

    The body turns at the orbit rate about the orbit normal, so the body-fixed
    force stays fixed in the LVLH frame (x radial, y along-track, z normal).
    """
    mass, tf = 10.0, 600.0
    n_rate = np.sqrt(MU / R0**3)
    force = np.array([1e-3, -2e-3, 1.5e-3])
    common = dict(inertia=np.diag([0.1, 0.2, 0.3]), rate=(0.0, 0.0, n_rate), dt=1.0, tf=tf, n=60)
    leak = _run(backend, kind, forces=[BodyFixedForceModel(force)], **common)
    free = _run(backend, kind, **common)
    ax, ay, az = force / mass
    t = leak["t"]
    nt = n_rate * t
    # Clohessy & Wiltshire (1960) relative motion under constant acceleration.
    x = ax / n_rate**2 * (1 - np.cos(nt)) + 2 * ay / n_rate**2 * (nt - np.sin(nt))
    y = 2 * ax / n_rate**2 * (np.sin(nt) - nt) + ay / n_rate**2 * (4 * (1 - np.cos(nt)) - 1.5 * nt**2)
    z = az / n_rate**2 * (1 - np.cos(nt))
    for row in range(t.size):
        r, v = free["satellite_position"][row], free["satellite_velocity"][row]
        radial = r / np.linalg.norm(r)
        normal = np.cross(r, v) / np.linalg.norm(np.cross(r, v))
        along = np.cross(normal, radial)
        delta = leak["satellite_position"][row] - r
        lvlh = np.array([delta @ radial, delta @ along, delta @ normal])
        expected = np.array([x[row], y[row], z[row]])
        # Linearisation error ~ |delta| / R0 (a few 1e-6 here).
        assert np.linalg.norm(lvlh - expected) <= 1e-4 * max(np.linalg.norm(expected), 1e-6)
    # Through the center of mass: no torque, so the rate stays the orbit rate.
    np.testing.assert_allclose(leak["satellite_rate"][:, 2], n_rate, rtol=1e-12)
    np.testing.assert_array_equal(leak["body_fixed_torque"], 0.0)


@pytest.mark.parametrize("kind", ("coupled_rk4", "coupled_dop853"))
@pytest.mark.parametrize("backend", BACKENDS)
def test_offset_leak_force_gives_r_cross_f_torque(backend: str, kind: str) -> None:
    # Point (0, 0.1, 0) m, force (1e-3, 0, 0) N: r x F = (0, 0, -1e-4) N m.
    out = _run(backend, kind, inertia=np.diag([0.1, 0.2, 0.3]),
               forces=[BodyFixedForceModel([1e-3, 0.0, 0.0], point_b=[0.0, 0.1, 0.0])])
    np.testing.assert_allclose(out["satellite_rate"][:, 2], -1e-4 * out["t"] / 0.3, rtol=1e-12, atol=1e-18)
    np.testing.assert_allclose(out["body_fixed_torque"], np.tile([0.0, 0.0, -1e-4], (out["t"].size, 1)),
                               rtol=1e-12, atol=1e-20)
    np.testing.assert_allclose(np.linalg.norm(out["body_fixed_force"], axis=1), 1e-3, rtol=1e-12)


def _held_draws(seed: int, sigma: float, count: int, stream: int = STREAM) -> np.ndarray:
    return np.array([sigma * standard_normals(np.uint64(seed), k, stream, 3) for k in range(count)])


@pytest.mark.parametrize("kind", ("coupled_rk4", "coupled_dop853", "fleet"))
@pytest.mark.parametrize("backend", BACKENDS)
def test_accelerometer_uses_current_plant_draw(backend: str, kind: str) -> None:
    """Sample every other plant tick, including the start and final endpoint."""
    sensor = Accelerometer(np.zeros(3), IDENTITY, IDENTITY, 1.0, 1e-30 * np.eye(3), np.zeros(3))
    mass, sigma, seed = 4.0, 1e-3, 5
    satellite = Satellite(
        SatelliteGeometry(mass, np.eye(3), []), ADCSSubsystem(sensors=[sensor], N=2)
    )
    state = State(
        AttitudeState(IDENTITY, np.zeros(3)),
        OrbitalState.from_cartesian((R0, 0.0, 0.0), (0.0, np.sqrt(MU / R0), 0.0), 2_461_000.5),
    )
    nominal = np.array([0.01, 0.0, 0.0])
    dynamics = DynamicsConfig(
        forces=[BodyFixedForceModel(nominal, noise=GaussianWhiteNoise(sigma))]
    )
    results = ResultsFormat(
        N=1, accelerometer_clean=True, accelerometer_reading=True, body_fixed_force=True
    )
    if kind == "fleet":
        result = simulate_constellation(
            satellite,
            Environment(),
            dynamics,
            [state, state],
            _solver("coupled_rk4", 0.25, 2.0),
            backend=backend,
            seed=seed,
            resultsformat=results,
        )
    else:
        result = simulate(
            satellite,
            Environment(),
            dynamics,
            state,
            _solver(kind, 0.25, 2.0),
            backend=backend,
            seed=seed,
            resultsformat=results,
        )
    for i, sat in enumerate(result.satellites.values()):
        member_seed = seed + i * 0x9E3779B97F4A7C15
        force = nominal + _held_draws(member_seed, sigma, 9)
        # The force acts through the centre of mass. All frames stay aligned.
        assert sat.body_fixed_force is not None
        np.testing.assert_allclose(sat.body_fixed_force, force, rtol=0, atol=1e-13)
        for samples in (sat.accelerometer_clean, sat.accelerometer_reading):
            assert samples is not None
            np.testing.assert_allclose(samples[::2], force[::2] / mass, rtol=0, atol=1e-13)
            assert np.isnan(samples[1::2]).all()


@pytest.mark.parametrize("kind", SOLVERS)
@pytest.mark.parametrize("backend", BACKENDS)
def test_noise_is_held_over_each_plant_step(backend: str, kind: str) -> None:
    """With an isotropic inertia, J dw over a step is exactly T_n dt."""
    j, sigma, dt, n_steps, seed = 0.2, 1e-6, 0.5, 400, 11
    nominal = np.array([1e-6, -2e-6, 5e-7])
    every = 4  # samples every 4 steps: DOP853 must still stop at each step
    out = _run(backend, kind, inertia=j * np.eye(3), dt=dt, tf=n_steps * dt, n=every, seed=seed,
               torques=[ConstantTorqueModel(nominal, noise=GaussianWhiteNoise(sigma))])
    held = nominal + _held_draws(seed, sigma, n_steps)
    momentum = j * out["satellite_rate"]
    expected = dt * held.reshape(-1, every, 3).sum(axis=1)
    np.testing.assert_allclose(np.diff(momentum, axis=0), expected, rtol=0, atol=1e-15)
    # The sample at step k reports the draw held over the step that starts there.
    np.testing.assert_allclose(out["disturbance_torque"][:-1], held[::every], rtol=0, atol=1e-21)


@pytest.mark.parametrize("backend", BACKENDS)
def test_noise_statistics(backend: str) -> None:
    sigma, n_steps = 1e-6, 2000
    nominal = np.array([3e-6, 0.0, -1e-6])
    out = _run(backend, "coupled_rk4", inertia=0.2 * np.eye(3), dt=0.1, tf=n_steps * 0.1, seed=4,
               torques=[ConstantTorqueModel(nominal, noise=GaussianWhiteNoise(sigma))])
    draws = out["disturbance_torque"][:-1]
    assert draws.shape == (n_steps, 3)
    mean = draws.mean(axis=0)
    std = draws.std(axis=0, ddof=1)
    centred = draws - mean
    lag1 = (centred[1:] * centred[:-1]).sum(axis=0) / (centred**2).sum(axis=0)
    assert np.all(np.abs(mean - nominal) < 4 * sigma / np.sqrt(n_steps))
    # Sample variance: (N-1) s^2 / sigma^2 is chi-square(N-1), relative std sqrt(2/(N-1)).
    assert np.all(np.abs(std**2 / sigma**2 - 1) < 4 * np.sqrt(2 / (n_steps - 1)))
    assert np.all(np.abs(lag1) < 4 / np.sqrt(n_steps))


@pytest.mark.parametrize("backend", BACKENDS)
def test_same_seed_repeats_and_sensors_do_not_shift_the_draws(backend: str) -> None:
    common = dict(inertia=np.diag([0.1, 0.2, 0.3]), dt=0.5, tf=10.0,
                  torques=[ConstantTorqueModel([0.0, 1e-6, 0.0], noise=GaussianWhiteNoise(1e-6))],
                  forces=[BodyFixedForceModel([1e-4, 0.0, 0.0], [0.0, 0.0, 0.05], GaussianWhiteNoise(1e-5))])
    first = _run(backend, "coupled_rk4", seed=21, **common)
    again = _run(backend, "coupled_rk4", seed=21, **common)
    other = _run(backend, "coupled_rk4", seed=22, **common)
    gyro = Gyroscope(np.zeros(3), IDENTITY, IDENTITY, 10.0, np.eye(3) * 1e-8, np.zeros(3))
    sensed = _run(backend, "coupled_rk4", seed=21, sensors=[gyro], **common)
    for name in ("satellite_attitude", "satellite_rate", "satellite_position", "disturbance_torque",
                 "body_fixed_force", "body_fixed_torque"):
        np.testing.assert_array_equal(first[name], again[name])
        np.testing.assert_array_equal(first[name], sensed[name])
    assert not np.array_equal(first["satellite_rate"], other["satellite_rate"])
    # The force model comes first, so it takes stream 0 and the torque stream 1.
    expected = np.array([0.0, 1e-6, 0.0]) + _held_draws(21, 1e-6, 1, STREAM + 1)[0]
    np.testing.assert_allclose(first["disturbance_torque"][0], expected, rtol=0, atol=1e-21)


@pytest.mark.parametrize("backend", BACKENDS)
def test_placement_and_split_solver_errors(backend: str) -> None:
    inertia = np.diag([0.1, 0.2, 0.3])
    with pytest.raises(TypeError):
        _run(backend, "coupled_rk4", inertia=inertia, forces=[ConstantTorqueModel(np.zeros(3))])
    with pytest.raises(TypeError):
        _run(backend, "coupled_rk4", inertia=inertia, torques=[BodyFixedForceModel(np.ones(3))])
    with pytest.raises(ValueError, match="body-fixed force"):
        _run(backend, "split", inertia=inertia, forces=[BodyFixedForceModel([1e-3, 0.0, 0.0])])
    # A zero force is harmless and the split solver accepts it.
    _run(backend, "split", inertia=inertia, tf=1.0, forces=[BodyFixedForceModel(np.zeros(3))])


@pytest.mark.parametrize("backend", BACKENDS)
def test_constellation_records_the_draw_each_satellite_flies(backend: str) -> None:
    """Each satellite's recorded draw equals its own J dw / dt (isotropic J)."""

    j, dt, n_steps = 0.2, 0.5, 40
    speed = np.sqrt(MU / R0)
    states = [
        State(AttitudeState(IDENTITY, np.zeros(3)),
              OrbitalState.from_cartesian((R0, 0.0, 0.0), (0.0, speed, 0.0), 2_461_000.5)),
        State(AttitudeState(IDENTITY, np.zeros(3)),
              OrbitalState.from_cartesian((0.0, R0, 0.0), (-speed, 0.0, 0.0), 2_461_000.5)),
    ]
    model = ConstantTorqueModel([1e-6, 0.0, -1e-6], noise=GaussianWhiteNoise(1e-6))
    result = simulate_constellation(
        Satellite(SatelliteGeometry(10.0, j * np.eye(3), []), ADCSSubsystem(N=1)),
        Environment(planetary_body=Earth()), DynamicsConfig(torques=[model]), states,
        CoupledSolver(CoupledRK4Propagator(dt), tf=n_steps * dt, progress=False),
        backend=backend, resultsformat=ResultsFormat(N=1, disturbance_torque=True), seed=5,
    )
    sats = list(result.satellites.values())
    for sat in sats:
        momentum = j * np.asarray(sat.fields["satellite_rate"])
        np.testing.assert_allclose(np.diff(momentum, axis=0) / dt, sat.fields["disturbance_torque"][:-1],
                                   rtol=0, atol=1e-15)
    assert not np.array_equal(sats[0].fields["disturbance_torque"], sats[1].fields["disturbance_torque"])


@pytest.mark.parametrize("backend", ("python", "cpp", "rust"))
def test_standalone_noise_replacement(backend: str) -> None:
    dynamics = import_module(f"GenADCS.backends.{backend}.dynamics")
    torque = dynamics.ConstantTorqueModel(np.zeros(3), GaussianWhiteNoise(1e-5))
    leak = dynamics.BodyFixedForceModel(np.zeros(3))
    z = _held_draws(7, 1.0, 1)[0]
    for model in (torque, leak):
        model.noise = Noise(np.diag([1e-10, 4e-10, 9e-10]), mean=1e-5, bounds=(-2e-5, 2e-5))
    expected = np.clip(1e-5 + np.array([1e-5, 2e-5, 3e-5]) * z, -2e-5, 2e-5)
    np.testing.assert_allclose(torque.evaluate(seed=7), expected, rtol=0, atol=1e-19)
    np.testing.assert_allclose(leak.evaluate(IDENTITY, seed=7)[0], expected, rtol=0, atol=1e-19)

    torque.noise = leak.noise = None
    np.testing.assert_array_equal(torque.evaluate(seed=7), np.zeros(3))
    np.testing.assert_array_equal(leak.evaluate(IDENTITY, seed=7)[0], np.zeros(3))


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("reuse_covariance", [False, True], ids=["replace", "reuse"])
def test_noise_drives_plant_recording_and_replay(
    backend: str, reuse_covariance: bool, tmp_path: Path
) -> None:
    torque = ConstantTorqueModel(np.zeros(3), GaussianWhiteNoise(1e-5))
    leak = BodyFixedForceModel(np.zeros(3))
    dynamics = DynamicsConfig(forces=[leak], torques=[torque])
    if reuse_covariance:
        # One scratch array configures two loads, then gets reused again.
        covariance = np.eye(3) * (2e-5) ** 2
        leak.noise = Noise(covariance)
        covariance *= 4
        torque.noise = Noise(covariance)
        covariance *= 4
    else:
        torque.noise = GaussianWhiteNoise(4e-5)
        leak.noise = GaussianWhiteNoise(2e-5)
    dt, inertia, seed = 0.5, 0.2, 7
    result = simulate(
        Satellite(SatelliteGeometry(10.0, inertia * np.eye(3), []), ADCSSubsystem(sensors=[], N=1)),
        Environment(),
        dynamics,
        State(
            AttitudeState(IDENTITY, np.zeros(3)),
            OrbitalState.from_cartesian([R0, 0.0, 0.0], [0.0, 7600.0, 0.0], 2461000.5),
        ),
        _solver("coupled_rk4", dt, 1.0),
        backend=backend,
        resultsformat=ResultsFormat(**FIELDS),
        seed=seed,
    )
    fields = result.satellites["sat_000"].fields
    # The leak acts through the centre of mass. Only the torque changes angular momentum.
    expected = _held_draws(seed, 4e-5, 2, STREAM + 1)
    np.testing.assert_allclose(
        inertia * np.diff(fields["satellite_rate"], axis=0), dt * expected, rtol=0, atol=1e-18
    )
    np.testing.assert_allclose(fields["disturbance_torque"][:2], expected, rtol=0, atol=1e-18)
    np.testing.assert_allclose(
        fields["body_fixed_force"][0], _held_draws(seed, 2e-5, 1)[0], rtol=0, atol=1e-18
    )
    path = tmp_path / "reassigned.h5"
    result.save(path)
    replay = SimulationResult.load(path).rerun().satellites["sat_000"].fields
    for name in ("satellite_rate", "satellite_velocity", "disturbance_torque", "body_fixed_force"):
        np.testing.assert_array_equal(fields[name], replay[name])


@pytest.mark.parametrize("backend", ("python", "cpp", "rust"))
def test_standalone_clips_noise_before_adding_nominal(backend: str) -> None:
    dynamics = import_module(f"GenADCS.backends.{backend}.dynamics")
    noise = import_module(f"GenADCS.backends.{backend}.noise").Noise
    nominal = np.array([3e-6, -2e-6, 1e-6])
    arm = np.array([0.0, 0.1, 0.0])
    covariance = 1e-12 * np.eye(3)
    fixed = noise(covariance, mean=1e-6, bounds=(0.0, 0.0))
    np.testing.assert_array_equal(dynamics.ConstantTorqueModel(nominal, fixed).evaluate(), nominal)
    force, torque = dynamics.BodyFixedForceModel(nominal, arm, fixed).evaluate(IDENTITY)
    np.testing.assert_array_equal(force, nominal)
    np.testing.assert_array_equal(torque, np.cross(arm, nominal))

    # With identical streams and no clipping, the random terms cancel.
    offset = np.array([1e-6, -3e-6, 2e-6])
    base = dynamics.ConstantTorqueModel(nominal, noise(covariance))
    shifted = dynamics.ConstantTorqueModel(nominal, noise(covariance, mean=offset))
    np.testing.assert_allclose(shifted.evaluate() - base.evaluate(), offset, rtol=0, atol=1e-20)


@pytest.mark.parametrize("kind", SOLVERS)
@pytest.mark.parametrize("backend", BACKENDS)
def test_shifted_and_clipped_torque_matches_impulse_and_history(backend: str, kind: str) -> None:
    j, sigma, dt, seed = 0.2, 1e-6, 0.5, 11
    nominal = np.array([3e-6, -2e-6, 1e-6])
    offset = np.array([1e-6, 2e-6, -1e-6])
    lower = np.array([0.0, -np.inf, -2e-6])
    upper = np.array([0.0, np.inf, 1e-6])
    noise = Noise(sigma**2 * np.eye(3), mean=offset, bounds=(lower, upper))
    out = _run(backend, kind, inertia=j * np.eye(3), dt=dt, tf=4.0, seed=seed,
               torques=[ConstantTorqueModel(nominal, noise)])
    draws = _held_draws(seed, sigma, len(out["t"]))
    held = nominal + np.clip(offset + draws, lower, upper)
    np.testing.assert_allclose(out["disturbance_torque"], held, rtol=0, atol=1e-20)
    momentum = j * np.diff(out["satellite_rate"], axis=0)
    np.testing.assert_allclose(momentum, dt * held[:-1], rtol=0, atol=1e-17)


@pytest.mark.parametrize("kind", ("coupled_rk4", "coupled_dop853"))
@pytest.mark.parametrize("backend", BACKENDS)
def test_bounded_leak_uses_one_draw_for_force_and_moment(backend: str, kind: str) -> None:
    j, dt, sigma = 0.2, 0.5, 1e-6
    arm = np.array([0.0, 0.1, 0.0])
    nominal = np.array([3e-6, -2e-6, 1e-6])
    fixed = np.array([-1e-6, 2e-6, 1e-6])
    noise = Noise(sigma**2 * np.eye(3), bounds=(fixed, fixed))
    # A covariance-only torque alongside the leak keeps its own stream and limits.
    out = _run(backend, kind, inertia=j * np.eye(3), dt=dt, tf=dt,
               forces=[BodyFixedForceModel(nominal, arm, noise)],
               torques=[ConstantTorqueModel(np.zeros(3), GaussianWhiteNoise(sigma))])
    moment = np.cross(arm, nominal + fixed)
    torque = _held_draws(0, sigma, 1, STREAM + 1)[0]
    np.testing.assert_allclose(out["body_fixed_force"][0], nominal + fixed, rtol=0, atol=1e-20)
    np.testing.assert_allclose(out["body_fixed_torque"][0], moment, rtol=0, atol=1e-20)
    np.testing.assert_allclose(j * out["satellite_rate"][-1], dt * (moment + torque),
                               rtol=0, atol=1e-17)
