"""Public-API tests for the non-recursive QUEST and TRIAD estimators.

The tests stay on the Python surface: ``AttitudeQUEST.resolve`` /
``AttitudeTRIAD.resolve`` for the determination kernels, ``EstimatorTable``
for the runtime registry, and ``simulate`` for the in-loop behavior (sensor
ticks, state machine hot-switching, hold-on-missing-data). No Numba objects
are imported or called here.
"""

import math
from typing import cast

import numpy as np
import pytest

from GenADCS import OnboardInputs
from GenADCS.backends.python.config import DynamicsConfig
from GenADCS.backends.python.environment import DE421, Earth, Environment, IGRF14
from GenADCS.backends.python.hardware import Satellite, SatelliteGeometry
from GenADCS.backends.python.hardware.ADCS_subsystem import (
    ADCSSubsystem,
    AttitudeEKF,
    AttitudeMEKF,
    AttitudeQUEST,
    AttitudeTRIAD,
)
from GenADCS.backends.python.hardware.ADCS_subsystem.estimator.runtime import (
    EstimatorTable,
)
from GenADCS.backends.python.hardware.ADCS_subsystem.sensors import (
    CoarseSunSensor,
    Gyroscope,
    Magnetometer,
    Sensor,
)
from GenADCS.backends.python.hardware.ADCS_subsystem.state_machine import (
    ADCSMode,
    ADCSStateMachine,
)
from GenADCS.backends.python.helpers.math.rotations.quaternion.conversions import (
    quaternion_to_dcm,
)
from GenADCS.backends.python.propagation import CoupledRK4Propagator
from GenADCS.backends.python.simulate import ResultsFormat, simulate
from GenADCS.backends.python.solver import CoupledSolver
from GenADCS.backends.python.state import AttitudeState, OrbitalState, State

IDENTITY = np.array([1.0, 0.0, 0.0, 0.0])
JD0 = 2461000.5


def _random_attitude(rng: np.random.Generator) -> np.ndarray:
    axis = rng.normal(size=3)
    axis /= np.linalg.norm(axis)
    angle = rng.uniform(0.0, 2.0 * np.pi)
    return np.concatenate(([np.cos(angle / 2.0)], np.sin(angle / 2.0) * axis))


def _error_rad(q: np.ndarray, q_true: np.ndarray) -> float:
    return 2.0 * np.arccos(min(1.0, abs(np.dot(q, q_true))))


def _sun_direction(jd: float) -> np.ndarray:
    """Low-precision analytic Sun direction (Meeus), accurate to ~0.01 deg.

    Pure NumPy on purpose: the tests avoid Numba, and this is far more accurate
    than the tolerances they assert.
    """
    n = jd - 2451545.0
    mean_lon = math.radians((280.460 + 0.9856474 * n) % 360.0)
    mean_anom = math.radians((357.528 + 0.9856003 * n) % 360.0)
    lon = mean_lon + math.radians(1.915) * math.sin(mean_anom) + math.radians(0.020) * math.sin(2.0 * mean_anom)
    eps = math.radians(23.439 - 3.6e-7 * n)
    v = np.array([math.cos(lon), math.cos(eps) * math.sin(lon), math.sin(eps) * math.sin(lon)])
    return v / np.linalg.norm(v)


def _attitude_looking(body_axis: np.ndarray, inertial_dir: np.ndarray) -> np.ndarray:
    """Quaternion ``q`` with ``quaternion_to_dcm(q) @ inertial_dir == body_axis``."""
    a = inertial_dir / np.linalg.norm(inertial_dir)
    b = body_axis / np.linalg.norm(body_axis)
    q = np.concatenate(([1.0 + np.dot(a, b)], np.cross(a, b)))
    return q / np.linalg.norm(q)


def _sun_aligned_attitude(jd: float) -> np.ndarray:
    """Attitude whose body +z axis points at the Sun at ``jd``.

    With a single coarse Sun sensor the fused Sun direction lies along its
    normal, so this keeps that pair exact (and the sensor lit).
    """
    return _attitude_looking(np.array([0.0, 0.0, 1.0]), _sun_direction(jd))


def _davenport_reference(bodies, references, weights):
    """Independent QUEST reference: eigenvector of Davenport's K matrix."""
    B = np.zeros((3, 3))
    z = np.zeros(3)
    for w, b, r in zip(weights, bodies, references):
        B += w * np.outer(b, r)
        z += w * np.cross(b, r)
    S = B + B.T
    sigma = np.trace(B)
    K = np.zeros((4, 4))
    K[:3, :3] = S - sigma * np.eye(3)
    K[:3, 3] = z
    K[3, :3] = z
    K[3, 3] = sigma
    _, vecs = np.linalg.eigh(K)
    v = vecs[:, -1]
    return np.concatenate((v[3:], v[:3]))


def _wahba_loss(q, bodies, references, weights):
    A = quaternion_to_dcm(q)
    return sum(
        w * np.sum(np.linalg.norm(b - A @ r) ** 2)
        for w, b, r in zip(weights, bodies, references)
    )


def _sensors() -> list[Sensor]:
    return cast(
        list[Sensor],
        [
            Magnetometer(
                np.zeros(3), IDENTITY, IDENTITY, 1e-3, np.eye(3) * (5e-8) ** 2, np.zeros(3)
            ),
            CoarseSunSensor(
                np.zeros(3),
                IDENTITY,
                IDENTITY,
                np.array([0.0, 0.0, 1.0]),
                1.0,
                10.0,
                1e-6,
                0.0,
                np.pi / 2.0,
            ),
            Gyroscope(
                np.zeros(3), IDENTITY, IDENTITY, 10.0, np.eye(3) * (1e-4) ** 2, np.zeros(3)
            ),
        ],
    )


def _circular_state(q: np.ndarray, sun: np.ndarray, sunlit: bool) -> State:
    """Circular orbit placed on the sunward or anti-sunward side of Earth."""
    radius = 6_878_137.0
    speed = math.sqrt(3.986004418e14 / radius)
    sign = 1.0 if sunlit else -1.0
    pos = sign * radius * sun
    axis = np.array([0.0, 0.0, 1.0])
    vel = speed * np.cross(axis, pos) / np.linalg.norm(np.cross(axis, pos))
    return State(
        AttitudeState(q, (0.0, 0.0, 0.0)),
        OrbitalState.from_cartesian(tuple(pos), tuple(vel), JD0),
    )


def _run(satellite: Satellite, state: State, tf: float, seed: int, **fmt) -> dict:
    defaults = dict(
        satellite_attitude=True,
        estimated_attitude=True,
        estimated_rate=True,
        estimated_covariance=True,
    )
    rows = simulate(
        satellite,
        Environment(
            planetary_body=Earth(), magnetic_field=IGRF14(), ephemeris=DE421()
        ),
        DynamicsConfig(forces=[], torques=[]),
        state,
        CoupledSolver(CoupledRK4Propagator(1.0), tf=tf),
        seed=seed,
        resultsformat=ResultsFormat(N=10, **{**defaults, **fmt}),
        onboard_inputs=OnboardInputs(orbit="ideal"),
    ).satellites["sat_000"]
    return rows.fields


# ---------------------------------------------------------------------------
# QUEST determination through AttitudeQUEST.resolve
# ---------------------------------------------------------------------------


def test_quest_resolve_recovers_exact_pairs():
    rng = np.random.default_rng(0)
    estimator = AttitudeQUEST()
    for _ in range(25):
        q_true = _random_attitude(rng)
        A_true = quaternion_to_dcm(q_true)
        n = int(rng.integers(2, 7))
        references = rng.normal(size=(n, 3))
        references /= np.linalg.norm(references, axis=1)[:, None]
        bodies = (A_true @ references.T).T
        weights = rng.uniform(0.5, 2.0, size=n)
        estimator.weights = np.ascontiguousarray(weights)
        q = estimator.resolve(bodies, references)
        assert _error_rad(q, q_true) < 1e-7
        np.testing.assert_allclose(np.linalg.norm(q), 1.0, atol=1e-12)


def test_quest_resolve_normalizes_inputs_and_weights():
    rng = np.random.default_rng(1)
    q_true = _random_attitude(rng)
    A_true = quaternion_to_dcm(q_true)
    references = rng.normal(size=(3, 3))
    bodies = (A_true @ references.T).T
    # Rows need not be unit length and weights need not sum to one.
    bodies = bodies * rng.uniform(0.1, 10.0, size=(3, 1))
    references = references * rng.uniform(0.1, 10.0, size=(3, 1))
    estimator = AttitudeQUEST(weights=np.array([1.0, 3.0, 0.2]))
    q = estimator.resolve(bodies, references)
    assert _error_rad(q, q_true) < 1e-7
    plain = AttitudeQUEST()
    q_unit = plain.resolve(
        bodies / np.linalg.norm(bodies, axis=1)[:, None], references
    )
    assert _error_rad(q_unit, q_true) < 1e-7


def test_quest_resolve_matches_davenport_eigenvector_reference():
    rng = np.random.default_rng(2)
    estimator = AttitudeQUEST()
    for _ in range(100):
        q_true = _random_attitude(rng)
        A_true = quaternion_to_dcm(q_true)
        n = int(rng.integers(2, 7))
        references = rng.normal(size=(n, 3))
        references /= np.linalg.norm(references, axis=1)[:, None]
        bodies = (A_true @ references.T).T + rng.normal(scale=0.05, size=(n, 3))
        bodies /= np.linalg.norm(bodies, axis=1)[:, None]
        weights = rng.uniform(0.2, 3.0, size=n)
        estimator.weights = np.ascontiguousarray(weights)
        q = estimator.resolve(bodies, references)
        reference = _davenport_reference(bodies, references, weights)
        assert _wahba_loss(q, bodies, references, weights) <= _wahba_loss(
            reference, bodies, references, weights
        ) + 1e-10


def test_quest_resolve_weight_dominance():
    # A dominant exact pair must be reproduced (near-)exactly, and its loss
    # must beat any unrelated attitude.
    rng = np.random.default_rng(7)
    q_a = _random_attitude(rng)
    q_b = _random_attitude(rng)
    r1 = np.array([1.0, 0.0, 0.0])
    r2 = np.array([0.0, 1.0, 0.0])
    b1 = quaternion_to_dcm(q_a) @ r1
    b2 = quaternion_to_dcm(q_b) @ r2
    bodies = np.vstack((b1, b2))
    references = np.vstack((r1, r2))
    estimator = AttitudeQUEST(weights=np.array([1e6, 1.0]))
    q = estimator.resolve(bodies, references)
    A = quaternion_to_dcm(q)
    np.testing.assert_allclose(A @ r1, b1, atol=1e-5)
    weights = np.array([1e6, 1.0])
    loss = _wahba_loss(q, bodies, references, weights)
    for _ in range(5):
        wrong = _random_attitude(rng)
        assert loss < _wahba_loss(wrong, bodies, references, weights)


def test_quest_class_resolves_defaults_to_unit_weights():
    rng = np.random.default_rng(4)
    q_true = _random_attitude(rng)
    A_true = quaternion_to_dcm(q_true)
    references = rng.normal(size=(3, 3))
    bodies = (A_true @ references.T).T
    estimator = AttitudeQUEST()
    assert estimator.weights is None
    q = estimator.resolve(bodies, references)
    assert _error_rad(q, q_true) < 1e-7


def test_quest_class_validates():
    with pytest.raises(ValueError):
        AttitudeQUEST(weights=np.array([1.0, -2.0]))
    with pytest.raises(ValueError):
        AttitudeQUEST(weights=np.array([1.0]))
    with pytest.raises(ValueError):
        AttitudeQUEST(weights=np.array([1.0, np.nan, 1.0]))
    estimator = AttitudeQUEST()
    bodies = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    references = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0]])
    with pytest.raises(ValueError):
        estimator.resolve(bodies, references[:, :2])
    with pytest.raises(ValueError):
        estimator.resolve(bodies[:1], references[:1])
    with pytest.raises(ValueError):
        estimator.resolve(bodies, np.vstack((references, references[:1])))
    zeros = bodies.copy()
    zeros[0] = 0.0
    with pytest.raises(ValueError):
        estimator.resolve(zeros, references)
    nan_bodies = bodies.copy()
    nan_bodies[1, 0] = np.nan
    with pytest.raises(ValueError):
        estimator.resolve(nan_bodies, references)


def test_quest_resolve_raises_on_degenerate_references():
    # Every reference along one direction: the roll about it is unobservable,
    # so the Wahba problem is rank-deficient and QUEST reports it.
    estimator = AttitudeQUEST()
    with pytest.raises(ValueError, match="degenerate"):
        estimator.resolve(
            np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]),
            np.array([[1.0, 0.0, 0.0], [3.0, 0.0, 0.0]]),
        )
    # Two distinct references still span a plane and resolve normally.
    q = estimator.resolve(
        np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]),
        np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]),
    )
    np.testing.assert_allclose(np.linalg.norm(q), 1.0, atol=1e-12)


# ---------------------------------------------------------------------------
# TRIAD determination through AttitudeTRIAD.resolve
# ---------------------------------------------------------------------------


def test_triad_resolve_reproduces_consistent_pairs_exactly():
    rng = np.random.default_rng(3)
    q_true = _random_attitude(rng)
    A_true = quaternion_to_dcm(q_true)
    r1 = rng.normal(size=3)
    r2 = rng.normal(size=3)
    b1 = A_true @ r1
    b2 = A_true @ r2
    estimator = AttitudeTRIAD()
    q = estimator.resolve(b1, b2, r1, r2)
    assert _error_rad(q, q_true) < 1e-9
    # The first pair is reproduced exactly and the map stays a rotation.
    np.testing.assert_allclose(
        quaternion_to_dcm(q) @ (r1 / np.linalg.norm(r1)),
        b1 / np.linalg.norm(b1),
        atol=1e-12,
    )


def test_triad_resolve_raises_on_parallel_directions():
    estimator = AttitudeTRIAD()
    with pytest.raises(ValueError):
        estimator.resolve(
            np.array([1.0, 0.0, 0.0]),
            np.array([2.0, 0.0, 0.0]),
            np.array([0.0, 1.0, 0.0]),
            np.array([0.0, 2.0, 0.0]),
        )
    with pytest.raises(ValueError):
        estimator.resolve(
            np.array([1.0, 0.0, 0.0]),
            np.array([0.0, 1.0, 0.0]),
            np.array([1.0, 0.0, 0.0]),
            np.array([3.0, 0.0, 0.0]),
        )


def test_triad_class_validates():
    estimator = AttitudeTRIAD()
    with pytest.raises(ValueError):
        estimator.resolve(np.array([1.0, 0.0]), np.array([0.0, 1.0, 0.0]), np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0]))
    with pytest.raises(ValueError):
        estimator.resolve(np.zeros(3), np.array([0.0, 1.0, 0.0]), np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0]))
    with pytest.raises(ValueError):
        estimator.resolve(
            np.array([1.0, 0.0, 0.0]),
            np.array([0.0, 1.0, 0.0]),
            np.array([1.0, np.inf, 0.0]),
            np.array([0.0, 1.0, 0.0]),
        )


# ---------------------------------------------------------------------------
# EstimatorTable registry (Python side)
# ---------------------------------------------------------------------------


def test_estimator_table_registers_and_flattens():
    table = EstimatorTable()
    inherit = table.register(None)
    idx_quest = table.register(AttitudeQUEST())
    idx_triad = table.register(AttitudeTRIAD())
    idx_mekf = table.register(
        AttitudeMEKF(IDENTITY, np.zeros(3), np.eye(6) * 1e-4, 1e-8)
    )
    assert (inherit, idx_quest, idx_triad, idx_mekf) == (0, 1, 2, 3)
    runtime = table.to_runtime()
    assert runtime.kinds.tolist() == [0, 9, 10, 1]
    assert runtime.quaternions.shape == (4, 4)
    assert runtime.covariances.shape == (4, 36)
    assert runtime.p_dims.tolist() == [6, 6, 6, 6]
    assert runtime.psds.shape == (4, 3, 3)
    assert runtime.ukf_params.shape == (4, 5)
    np.testing.assert_allclose(runtime.covariances[idx_mekf], (np.eye(6) * 1e-4).ravel())
    np.testing.assert_allclose(runtime.covariances[idx_quest], np.zeros(36))
    with pytest.raises(TypeError):
        table.register(object())


def test_estimator_table_takes_mixed_covariance_sizes():
    # Each row keeps its own size; a switch carries the estimate across them.
    table = EstimatorTable()
    table.register(AttitudeEKF(IDENTITY, np.zeros(3), np.eye(7) * 0.1, 1e-8))
    table.register(AttitudeQUEST())
    assert table.to_runtime().p_dims.tolist() == [6, 7, 6]


# ---------------------------------------------------------------------------
# In-loop behavior through simulate()
# ---------------------------------------------------------------------------


def test_simulate_quest_resolves_when_pairs_available() -> None:
    q_init = _sun_aligned_attitude(JD0)
    satellite = Satellite(
        SatelliteGeometry(4.0, np.diag([0.035, 0.035, 0.008]), []),
        ADCSSubsystem(sensors=_sensors(), estimator=AttitudeQUEST()),
    )
    state = _circular_state(q_init, _sun_direction(JD0), sunlit=True)
    fields = _run(satellite, state, tf=600.0, seed=1)
    attitude = fields["satellite_attitude"]
    estimated = fields["estimated_attitude"]
    rate = fields["estimated_rate"]
    covariance = fields["estimated_covariance"]
    assert estimated.shape[0] > 1
    # The magnetometer plus coarse Sun pairs resolve the attitude exactly.
    for q_est, q_true in zip(estimated, attitude):
        assert _error_rad(q_est, q_true) < np.radians(2.0)
    # QUEST writes the weighted least-squares (Wahba) attitude covariance into
    # the top-left 3x3 block each tick; the rate and coupling blocks stay zero,
    # and the gyro noise sets the rate directly.
    for row in covariance:
        cov = np.asarray(row).reshape(6, 6)
        np.testing.assert_allclose(cov[:, 3:], 0.0, atol=0.0)
        np.testing.assert_allclose(cov[3:, :], 0.0, atol=0.0)
        p_att = cov[:3, :3]
        assert np.all(np.isfinite(p_att))
        np.testing.assert_allclose(p_att, p_att.T, atol=0.0)
    assert np.all(np.abs(rate) < 1e-3)


def test_simulate_quest_holds_in_eclipse() -> None:
    # Anti-sunward: the coarse Sun reading is NaN in eclipse, leaving a single
    # magnetometer pair, so QUEST must hold its (wrong) initial attitude.
    q_true = _sun_aligned_attitude(JD0)
    satellite = Satellite(
        SatelliteGeometry(4.0, np.diag([0.035, 0.035, 0.008]), []),
        ADCSSubsystem(sensors=_sensors(), estimator=AttitudeQUEST()),
    )
    state = _circular_state(q_true, _sun_direction(JD0), sunlit=False)
    fields = _run(satellite, state, tf=300.0, seed=1)
    estimated = fields["estimated_attitude"]
    assert estimated.shape[0] > 1
    # Held at the estimator's initial identity, never near the truth.
    for q_est in estimated:
        np.testing.assert_allclose(q_est, IDENTITY, atol=0.0)
    assert _error_rad(estimated[0], q_true) > np.radians(30.0)


def test_simulate_quest_holds_when_sun_behind_normal() -> None:
    # Sunlit but Sun behind the sensor normal: the reading is zero, below the
    # three-sigma lit gate, so only the magnetometer pair remains and QUEST
    # holds its initial attitude.
    sun = _sun_direction(JD0)
    q_true = _attitude_looking(np.array([0.0, 0.0, -1.0]), sun)
    satellite = Satellite(
        SatelliteGeometry(4.0, np.diag([0.035, 0.035, 0.008]), []),
        ADCSSubsystem(sensors=_sensors(), estimator=AttitudeQUEST()),
    )
    state = _circular_state(q_true, sun, sunlit=True)
    fields = _run(satellite, state, tf=300.0, seed=1)
    estimated = fields["estimated_attitude"]
    assert estimated.shape[0] > 1
    for q_est in estimated:
        np.testing.assert_allclose(q_est, IDENTITY, atol=0.0)
    assert _error_rad(estimated[0], q_true) > np.radians(30.0)


def test_simulate_switches_estimator_with_state_machine() -> None:
    # Safe mode resolves attitude with QUEST at every tick; a timeline event
    # hot-swaps to a recursive MEKF in nominal mode.
    q_init = _sun_aligned_attitude(JD0)
    sm = ADCSStateMachine(
        initial="safe",
        modes=[
            ADCSMode(name="safe", estimator=AttitudeQUEST()),
            ADCSMode(
                name="nominal",
                # Deliberately pass IDENTITY as q0 so only a warm handoff from
                # QUEST keeps the MEKF aligned with the true attitude.
                estimator=AttitudeMEKF(IDENTITY, np.zeros(3), np.eye(6) * 1e-4, 1e-8),
            ),
        ],
        timeline=[(600.0, "nominal")],
    )
    satellite = Satellite(
        SatelliteGeometry(4.0, np.diag([0.035, 0.035, 0.008]), []),
        ADCSSubsystem(sensors=_sensors(), state_machine=sm),
    )
    state = _circular_state(q_init, _sun_direction(JD0), sunlit=True)
    fields = _run(
        satellite, state, tf=1200.0, seed=3, adcs_mode=True
    )
    attitude = fields["satellite_attitude"]
    estimated = fields["estimated_attitude"]
    covariance = fields["estimated_covariance"]
    modes = fields["adcs_mode"]
    assert estimated.shape == attitude.shape
    assert modes[-1, 0] == 1.0
    safe = modes[:, 0] == 0.0
    nominal = modes[:, 0] == 1.0
    assert safe.any() and nominal.any()
    # QUEST keeps the estimate near the truth ...
    for q_est, q_true in zip(estimated[safe], attitude[safe]):
        assert _error_rad(q_est, q_true) < np.radians(2.0)
    # ... and records the Wahba attitude covariance in its top-left block while
    # the MEKF seeds its P0 after the switch (the mode change lands at the end
    # of a tick, so the first nominal row can still come from QUEST).
    for row in covariance[safe]:
        cov = np.asarray(row).reshape(6, 6)
        np.testing.assert_allclose(cov[:, 3:], 0.0, atol=0.0)
        np.testing.assert_allclose(cov[3:, :], 0.0, atol=0.0)
    after = covariance[nominal]
    assert np.any(np.trace(after.reshape(after.shape[0], 6, 6), axis1=1, axis2=2) > 0.0)
    assert np.all(np.isfinite(after))
    for q_est, q_true in zip(estimated[nominal], attitude[nominal]):
        assert _error_rad(q_est, q_true) < np.radians(2.0)


def test_simulate_switches_estimator_with_reset_flag() -> None:
    # With reset_estimator=True, entering nominal mode cold-resets q/w to the
    # MEKF's own initial state instead of warm-starting from QUEST. Using a
    # tight P0 ensures the MEKF holds the reset prior rather than immediately
    # re-converging to truth from the measurements.
    q_init = _sun_aligned_attitude(JD0)
    sm = ADCSStateMachine(
        initial="safe",
        modes=[
            ADCSMode(name="safe", estimator=AttitudeQUEST()),
            ADCSMode(
                name="nominal",
                estimator=AttitudeMEKF(IDENTITY, np.zeros(3), np.eye(6) * 1e-12, 1e-12),
                reset_estimator=True,
            ),
        ],
        timeline=[(600.0, "nominal")],
    )
    satellite = Satellite(
        SatelliteGeometry(4.0, np.diag([0.035, 0.035, 0.008]), []),
        ADCSSubsystem(sensors=_sensors(), state_machine=sm),
    )
    state = _circular_state(q_init, _sun_direction(JD0), sunlit=True)
    fields = _run(satellite, state, tf=700.0, seed=3, adcs_mode=True)
    modes = fields["adcs_mode"]
    estimated = fields["estimated_attitude"]
    attitude = fields["satellite_attitude"]
    nominal = modes[:, 0] == 1.0
    assert nominal.any()
    # After the cold reset, the MEKF starts far from truth near IDENTITY.
    assert np.any(
        [_error_rad(q_est, q_true) > np.radians(20.0) for q_est, q_true in zip(estimated[nominal], attitude[nominal])]
    )