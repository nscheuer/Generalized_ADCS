"""Conformance: the estimate carried across estimator switches in simulate().

The satellites are built from the public Python API and handed to
``simulate(backend=...)``. Every expected value is computed here with numpy,
never from another backend or from GenADCS estimator code:

- The attitude quaternion maps inertial to body components, and a body rate
  ``w`` turns it by ``q(t + dt) = Exp(-w dt) (x) q(t)``
  (``test_true_attitude_turns_by_minus_the_rate`` checks this on the true
  attitude of a spinning satellite). With the error ``q_true = Exp(dtheta)
  (x) q`` a rate error therefore drives ``d(dtheta)/dt = -dw``.
- A satellite at rest with every sensor switched off in a filter's mode only
  predicts. With zero estimated rate and no torque, ``d(dw)/dt = 0``, so one
  tick maps the covariance of ``[dtheta, dw]`` through
  ``F = [[I, -dt I], [0, I]]`` exactly (``P -> F P F^T``; the process noise
  is set to 1e-20 and does not show).
- The covariance a switch hands over is assembled by hand from named blocks:
  blocks both estimators have are copied with their cross terms, a block the
  outgoing estimator lacks (or holds as NaN) keeps the incoming prior, and
  the cross terms between a copied and a kept block are zero.
- The QUEST attitude block is the first-order covariance of a hand-written
  SVD Wahba solver (M. D. Shuster and S. D. Oh, "Three-Axis Attitude
  Determination from Vector Observations," Journal of Guidance and Control
  4(1), 1981, pp. 70-77, doi:10.2514/3.19717).
- The 7x7 covariance of ``AttitudeEKF`` is compared in the tangent space,
  ``J P J^T`` with ``J = 2 [-q_v, q_0 I + [q_v]x]`` on the quaternion rows
  (F. L. Markley, "Attitude Error Representations for Kalman Filtering,"
  Journal of Guidance, Control, and Dynamics 26(2), 2003, pp. 311-317,
  doi:10.2514/2.5048).
- With noisy sensors the filter error after the switch is checked against the
  true attitude and against its own covariance (normalized estimation error
  squared, three degrees of freedom).
"""

import math
from typing import Any

import numpy as np
import pytest

from GenADCS import (
    DE421,
    IGRF14,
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
    OnboardInputs,
    OrbitalSolver,
    OrbitalState,
    ResultsFormat,
    RK4AttitudePropagator,
    Satellite,
    SatelliteGeometry,
    Solver,
    State,
    simulate,
)
from GenADCS.backends.python.hardware.ADCS_subsystem import (
    AttitudeBatchedUKF,
    AttitudeEKF,
    AttitudeMEKF,
    AttitudeQUEST,
    AttitudeREQUEST,
    AttitudeTRIAD,
    AttitudeSequentialSRUKF,
    AttitudeSequentialUKF,
    AugmentedAttitudeMEKF,
    AugmentedAttitudeSRUKF,
    AugmentedAttitudeUKF,
)
from GenADCS.backends.python.hardware.ADCS_subsystem.sensors import (
    CoarseSunSensor,
    Gyroscope,
    Magnetometer,
)
from GenADCS.backends.python.hardware.ADCS_subsystem.state_machine import (
    ADCSMode,
    ADCSStateMachine,
)

IDENTITY = np.array([1.0, 0.0, 0.0, 0.0])
BACKENDS = ("Python", "C", "Rust")
RUNS = (
    ("Python", "split"),
    ("Python", "rk4"),
    ("Python", "dop853"),
    ("C", "split"),
    ("C", "rk4"),
    ("C", "dop853"),
    ("Rust", "split"),
    ("Rust", "rk4"),
    ("Rust", "dop853"),
)
JD0 = 2_461_000.5
DT = 1.0
Q0 = np.array([0.8, 0.3, -0.4, 0.33]) / np.linalg.norm([0.8, 0.3, -0.4, 0.33])
AT_REST = (0.0, 0.0, 0.0)
MAG_STD = 1e-7  # T, isotropic: about 3e-3 rad of direction noise
SIGMA_FLOOR = 1e-6  # rad: the sigma of a noise-free direction
CUBE = ([1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1])
OFF = {"*": False}
NO_NOISE = 1e-20  # process noise PSD of the predict-only filters
# One tick of [dtheta, dw] for a body at rest without torque.
F = np.block([[np.eye(3), -DT * np.eye(3)], [np.zeros((3, 3)), np.eye(3)]])


# ----------------------------------------------------------------- reference
def _sun_direction(jd: float) -> np.ndarray:
    """Low-precision solar ephemeris, only to put the orbit in sun or shadow."""
    n = jd - 2451545.0
    mean_lon = math.radians((280.460 + 0.9856474 * n) % 360.0)
    anomaly = math.radians((357.528 + 0.9856003 * n) % 360.0)
    lon = mean_lon + math.radians(1.915) * math.sin(anomaly) + math.radians(0.02) * math.sin(
        2.0 * anomaly
    )
    eps = math.radians(23.439 - 3.6e-7 * n)
    v = np.array([math.cos(lon), math.cos(eps) * math.sin(lon), math.sin(eps) * math.sin(lon)])
    return v / np.linalg.norm(v)


def _spd(n: int, seed: int, scale: float, rate_scale: float = 1.0) -> np.ndarray:
    """A full symmetric positive definite matrix (nonzero cross terms).

    ``rate_scale`` scales the standard deviations of entries 3:6.
    """
    a = np.random.default_rng(seed).normal(size=(n, n))
    p = scale * (a @ a.T / n + 0.5 * np.eye(n))
    d = np.ones(n)
    d[3:6] = rate_scale
    return p * np.outer(d, d)


def _multiply(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.concatenate(
        ([a[0] * b[0] - a[1:] @ b[1:]], a[0] * b[1:] + b[0] * a[1:] + np.cross(a[1:], b[1:]))
    )


def _error_vector(q: np.ndarray, q_true: np.ndarray) -> np.ndarray:
    """Body-frame rotation vector ``d`` with ``q_true = Exp(d) (x) q``."""
    q = np.asarray(q, dtype=float)
    dq = _multiply(np.asarray(q_true, dtype=float), np.concatenate(([q[0]], -q[1:])))
    if dq[0] < 0.0:
        dq = -dq
    norm = np.linalg.norm(dq[1:])
    if norm == 0.0:
        return np.zeros(3)
    return 2.0 * math.atan2(norm, dq[0]) * dq[1:] / norm


def _angle(q: np.ndarray, q_true: np.ndarray) -> float:
    return float(np.linalg.norm(_error_vector(q, q_true)))


def _cube_sun(row: np.ndarray) -> np.ndarray:
    # A face turned away from the Sun reads 0 (Python, Rust) or NaN (C++).
    row = np.nan_to_num(np.asarray(row, dtype=float), nan=0.0)
    s = np.array([row[0] - row[1], row[2] - row[3], row[4] - row[5]])
    return s / np.linalg.norm(s)


def _wahba_by_hand(bodies: np.ndarray, references: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Reference-to-body DCM minimizing Wahba's loss, by SVD."""
    u, _, vt = np.linalg.svd((weights[:, None] * bodies).T @ references)
    return u @ np.diag([1.0, 1.0, np.linalg.det(u) * np.linalg.det(vt)]) @ vt


def _wahba_covariance(bodies: np.ndarray, sigmas: np.ndarray) -> np.ndarray:
    """First-order body-frame covariance of the SVD Wahba solution.

    Central differences, each body direction moved in its tangent plane by
    its noise sigma. The references equal the bodies (the covariance depends
    only on the body geometry), so the unperturbed solution is the identity.
    """
    references = bodies.copy()
    weights = 1.0 / sigmas**2
    columns = []
    step = 1e-4
    for i, (b, sigma) in enumerate(zip(bodies, sigmas)):
        t1 = np.cross(b, [1.0, 0.0, 0.0] if abs(b[0]) < 0.9 else [0.0, 1.0, 0.0])
        t1 /= np.linalg.norm(t1)
        for axis in (t1, np.cross(b, t1)):
            delta = []
            for sign in (1.0, -1.0):
                moved = bodies.copy()
                moved[i] = b + sign * step * np.cross(axis, b)
                moved[i] /= np.linalg.norm(moved[i])
                e = _wahba_by_hand(moved, references, weights)
                delta.append(0.5 * np.array([e[2, 1] - e[1, 2], e[0, 2] - e[2, 0], e[1, 0] - e[0, 1]]))
            columns.append(sigma * (delta[0] - delta[1]) / (2.0 * step))
    jacobian = np.column_stack(columns)
    return jacobian @ jacobian.T


def _quest_block(fields: dict, tick: int) -> np.ndarray:
    """The QUEST attitude covariance of ``tick`` from that tick's readings."""
    mag = np.asarray(fields["magnetometer_reading"][tick])
    bodies = np.array([_cube_sun(fields["coarse_sun_sensor_reading"][tick]), mag / np.linalg.norm(mag)])
    return _wahba_covariance(bodies, np.array([SIGMA_FLOOR, MAG_STD / np.linalg.norm(mag)]))


def _tangent(p7: np.ndarray, q: np.ndarray) -> np.ndarray:
    """The 6x6 covariance of ``[dtheta, w]`` for an EKF covariance of ``[q, w]``."""
    q0, qv = q[0], q[1:]
    cross = np.array([[0.0, -qv[2], qv[1]], [qv[2], 0.0, -qv[0]], [-qv[1], qv[0], 0.0]])
    j = np.zeros((6, 7))
    j[:3, 0] = -2.0 * qv
    j[:3, 1:4] = 2.0 * (q0 * np.eye(3) + cross)
    j[3:, 4:] = np.eye(3)
    return j @ p7 @ j.T


def _predict(p: np.ndarray, ticks: int) -> np.ndarray:
    for _ in range(ticks):
        p = F @ p @ F.T
    return p


def _assert_close(actual: np.ndarray, expected: np.ndarray, rtol: float = 1e-6) -> None:
    np.testing.assert_allclose(actual, expected, rtol=rtol, atol=rtol * np.max(np.abs(expected)))


# ----------------------------------------------------------------- scenario
def _magnetometer(std: float = MAG_STD) -> Magnetometer:
    return Magnetometer(np.zeros(3), IDENTITY, IDENTITY, 1.0, np.eye(3) * std**2, np.zeros(3))


def _gyroscope(std: float = 1e-4, estimate_bias: bool = False) -> Gyroscope:
    return Gyroscope(
        np.zeros(3), IDENTITY, IDENTITY, 1.0, np.eye(3) * std**2, np.zeros(3),
        estimate_bias=estimate_bias,
    )


def _cube(variance: float = 1e-30) -> list:
    return [
        CoarseSunSensor(
            np.zeros(3), IDENTITY, IDENTITY, np.asarray(n, float), 1.0, 10.0, variance, 0.0, np.pi / 2
        )
        for n in CUBE
    ]


def _state(q: np.ndarray, rate=AT_REST, sunlit: bool = True) -> State:
    radius = 6_878_137.0
    speed = math.sqrt(3.986004418e14 / radius)
    pos = (1.0 if sunlit else -1.0) * radius * _sun_direction(JD0)
    axis = np.array([0.0, 0.0, 1.0])
    vel = speed * np.cross(axis, pos) / np.linalg.norm(np.cross(axis, pos))
    return State(AttitudeState(q, tuple(rate)), OrbitalState.from_cartesian(tuple(pos), tuple(vel), JD0))


def _solver(name: str, tf: float) -> Any:
    if name == "split":
        return Solver(
            orbital=OrbitalSolver(KeplerianOrbitalPropagator(DT)),
            attitude=AttitudeSolver(RK4AttitudePropagator(DT)),
            tf=tf,
            progress=False,
        )
    propagator = CoupledRK4Propagator if name == "rk4" else CoupledDOP853Propagator
    return CoupledSolver(propagator(DT), tf=tf, progress=False)


def _run(
    sensors: list,
    modes: list,
    timeline: list,
    state: State,
    tf: float,
    backend: str,
    solver: str = "rk4",
    seed: int = 3,
    **fmt: Any,
) -> dict[str, np.ndarray]:
    machine = ADCSStateMachine(initial=modes[0].name, modes=modes, timeline=timeline)
    satellite = Satellite(
        SatelliteGeometry(4.0, np.diag([0.035, 0.035, 0.008]), []),
        ADCSSubsystem(sensors=sensors, state_machine=machine),
    )
    fields = dict(
        satellite_attitude=True,
        estimated_attitude=True,
        estimated_rate=True,
        estimated_covariance=True,
        magnetometer_reading=True,
        coarse_sun_sensor_reading=True,
        adcs_mode=True,
    )
    fields.update(fmt)
    result = simulate(
        satellite,
        Environment(planetary_body=Earth(), magnetic_field=IGRF14(), ephemeris=DE421()),
        DynamicsConfig(forces=[], torques=[]),
        state,
        _solver(solver, tf),
        onboard_inputs=OnboardInputs(orbit="ideal"),
        backend=backend,
        seed=seed,
        resultsformat=ResultsFormat(N=1, **fields),
    )
    return result.satellites["sat_000"].fields


def _covariances(fields: dict[str, np.ndarray], n: int = 6) -> np.ndarray:
    return np.asarray(fields["estimated_covariance"])[:, : n * n].reshape(-1, n, n)


# ----------------------------------------------------------------- tests
@pytest.mark.parametrize("backend", BACKENDS)
def test_true_attitude_turns_by_minus_the_rate(backend: str) -> None:
    # The sign in F: a steady spin about the symmetry axis (no torque).
    spin = np.array([0.0, 0.0, 0.05])
    modes = [ADCSMode(name="safe", estimator=AttitudeQUEST())]
    fields = _run([_magnetometer(), *_cube()], modes, [], _state(Q0, spin), 4.0, backend)
    half = 0.5 * np.linalg.norm(spin) * DT
    step = np.concatenate(([math.cos(half)], -math.sin(half) * spin / np.linalg.norm(spin)))
    truth = np.asarray(fields["satellite_attitude"])
    for tick in range(4):
        assert _angle(truth[tick + 1], _multiply(step, truth[tick])) < 1e-9


@pytest.mark.parametrize(("backend", "solver"), RUNS)
def test_quest_attitude_covariance_carries_into_the_mekf(backend: str, solver: str) -> None:
    # QUEST until t = 5 s, then a MEKF that only predicts. QUEST has an
    # attitude block and no rate covariance (and no gyro here, so its rate
    # stays zero): the MEKF keeps QUEST's attitude block and its own rate
    # block, with zero cross terms, instead of its own prior.
    prior = _spd(6, 1, 1e-2, rate_scale=1e-4)
    modes = [
        ADCSMode(name="safe", estimator=AttitudeQUEST()),
        ADCSMode(
            name="fine",
            estimator=AttitudeMEKF(IDENTITY, np.zeros(3), prior, NO_NOISE),
            sensors=OFF,
        ),
    ]
    fields = _run([_magnetometer(), *_cube()], modes, [(5.0, "fine")], _state(Q0), 8.0, backend, solver)
    np.testing.assert_array_equal(fields["adcs_mode"][:, 0], [0] * 5 + [1] * 4)
    covariances = _covariances(fields)
    quest = _quest_block(fields, 4)
    # The last QUEST row: its own block, checked against the hand solver.
    _assert_close(covariances[4][:3, :3], quest, rtol=1e-4)
    carried = np.zeros((6, 6))
    carried[:3, :3] = covariances[4][:3, :3]
    carried[3:, 3:] = prior[3:, 3:]
    for tick in range(5, 9):
        _assert_close(covariances[tick], _predict(carried, tick - 4))
    # The attitude trace stays QUEST's (about 2e-5 rad^2); it does not jump
    # to the MEKF prior (about 3e-2 rad^2).
    assert np.trace(quest) < 1e-2 * np.trace(prior[:3, :3])
    assert np.trace(covariances[5][:3, :3]) < 1.01 * np.trace(quest)
    # The MEKF starts from QUEST's attitude, not from its own identity.
    assert _angle(fields["estimated_attitude"][4], Q0) < 0.05
    for tick in range(5, 9):
        assert _angle(fields["estimated_attitude"][tick], fields["estimated_attitude"][4]) < 1e-9


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize(
    "cls",
    (AttitudeSequentialUKF, AttitudeSequentialSRUKF, AttitudeBatchedUKF,
     AugmentedAttitudeUKF, AugmentedAttitudeSRUKF),
)
@pytest.mark.parametrize("reset", (False, True), ids=("carry", "own-prior"))
def test_quest_to_ukf_uses_disjoint_observations(backend: str, cls: Any, reset: bool) -> None:
    # QUEST observes two directions at t=0. At t=1 the UKF sees only a fresh
    # gyro sample. Reprocessing the acquisition vectors would shrink the
    # attitude covariance, even if the estimated direction hardly changed.
    prior = np.diag([1e-2] * 3 + [1e-8] * 3)
    modes = [
        ADCSMode(name="acquire", estimator=AttitudeQUEST(), sensors={"Gyroscope": False}),
        ADCSMode(
            name="track",
            estimator=cls(IDENTITY, np.zeros(3), prior, NO_NOISE),
            sensors={"*": False, "Gyroscope": True},
            reset_estimator=reset,
        ),
    ]
    fields = _run(
        [_magnetometer(), *_cube(), _gyroscope(std=1e-4)], modes, [(DT, "track")],
        _state(Q0), DT, backend, gyroscope_reading=True,
    )
    np.testing.assert_array_equal(fields["adcs_mode"][:, 0], [0, 1])
    assert np.isnan(fields["gyroscope_reading"][0]).all()
    assert np.isnan(fields["magnetometer_reading"][1]).all()
    assert np.isnan(fields["coarse_sun_sensor_reading"][1]).all()
    z = fields["gyroscope_reading"][1]
    assert np.isfinite(z).all() and np.linalg.norm(z) > 1e-6

    # At rest the rate variance and gyro noise are both 1e-8. Prediction
    # introduces -dt * P_rate cross-covariance, so the gains are -dt/2 and 1/2.
    q = fields["estimated_attitude"]
    assert _angle(q[0], Q0) < 0.05
    start = IDENTITY if reset else q[0]
    np.testing.assert_allclose(_error_vector(start, q[1]), -0.5 * DT * z, atol=1e-10)
    np.testing.assert_allclose(fields["estimated_rate"][1], 0.5 * z, atol=1e-10)

    # Independent Wahba covariance from the acquisition readings. The reset
    # through this tiny correction contributes less than 1e-9 rad^2 here.
    attitude = prior[:3, :3] if reset else _quest_block(fields, 0)
    posterior = _covariances(fields)[1]
    _assert_close(posterior[:3, :3], attitude + 5e-9 * DT**2 * np.eye(3), rtol=1e-4)
    np.testing.assert_allclose(posterior[3:, 3:], 5e-9 * np.eye(3), atol=1e-15)


@pytest.mark.parametrize(("backend", "solver"), RUNS)
def test_quest_without_a_solution_leaves_the_mekf_prior(backend: str, solver: str) -> None:
    # In eclipse the magnetometer alone gives no attitude: QUEST holds its
    # attitude and records a NaN attitude block. The MEKF then keeps its
    # whole prior covariance (cross terms included) and the held attitude.
    prior = _spd(6, 2, 1e-2)
    held = np.array([0.5, -0.5, 0.5, 0.5])
    modes = [
        ADCSMode(name="safe", estimator=AttitudeQUEST()),
        ADCSMode(
            name="fine", estimator=AttitudeMEKF(held, np.zeros(3), prior, NO_NOISE), sensors=OFF
        ),
    ]
    fields = _run(
        [_magnetometer(), *_cube()], modes, [(5.0, "fine")], _state(Q0, sunlit=False), 8.0, backend, solver
    )
    covariances = _covariances(fields)
    assert np.all(np.isnan(covariances[:5, :3, :3]))
    for tick in range(5, 9):
        assert np.all(np.isfinite(covariances[tick]))
        _assert_close(covariances[tick], _predict(prior, tick - 4))
        # QUEST never had a solution, so the attitude it held is its own
        # initial one (the identity), not the MEKF's.
        assert _angle(fields["estimated_attitude"][tick], IDENTITY) < 1e-9


@pytest.mark.parametrize("backend", BACKENDS)
def test_nearly_exact_sun_readings_keep_mekf_covariance_positive_semidefinite(backend: str) -> None:
    # The QUEST reset at t=4 would otherwise hide a negative variance at t=3.
    prior = _spd(6, 3, 1e-4)
    modes = [ADCSMode(name="fine", estimator=AttitudeMEKF(Q0, np.zeros(3), prior, NO_NOISE))]
    fields = _run([_magnetometer(), *_cube(1e-30)], modes, [], _state(Q0), 3.0, backend)
    covariance = _covariances(fields)
    assert len(covariance) == 4
    assert np.all(np.isfinite(covariance))
    for sample in covariance:
        scale = np.linalg.svd(sample, compute_uv=False)[0]
        assert np.linalg.eigvalsh(sample)[0] >= -128 * np.finfo(float).eps * scale


@pytest.mark.parametrize("backend", BACKENDS)
def test_mekf_to_quest_keeps_the_quest_covariance_layout(backend: str) -> None:
    # Into QUEST only the attitude and rate carry: QUEST writes its own
    # attitude block every tick and has no rate covariance.
    modes = [
        ADCSMode(name="fine", estimator=AttitudeMEKF(Q0, np.zeros(3), _spd(6, 3, 1e-4), NO_NOISE)),
        ADCSMode(name="safe", estimator=AttitudeQUEST()),
    ]
    fields = _run([_magnetometer(), *_cube()], modes, [(4.0, "safe")], _state(Q0), 6.0, backend)
    covariances = _covariances(fields)
    for tick in range(4, 7):
        expected = np.zeros((6, 6))
        expected[:3, :3] = _quest_block(fields, tick)
        _assert_close(covariances[tick], expected, rtol=1e-4)
        np.testing.assert_array_equal(covariances[tick][3:, :], 0.0)
        np.testing.assert_array_equal(covariances[tick][:, 3:], 0.0)


@pytest.mark.parametrize(("backend", "solver"), RUNS)
def test_mixed_sizes_carry_through_named_blocks(backend: str, solver: str) -> None:
    # QUEST (6x6), the EKF (7x7), an augmented MEKF with a gyro bias (9x9)
    # and a MEKF (6x6) in one state machine; the filters only predict.
    #   - QUEST -> EKF: QUEST's attitude block, the EKF's own rate block;
    #   - EKF -> augmented: attitude and rate with their cross terms, the
    #     bias block at the augmented prior, no cross terms with it;
    #   - augmented -> MEKF: attitude and rate, the bias dropped.
    # So the [dtheta, w] covariance runs through F from the last QUEST tick.
    ekf_prior = np.zeros((7, 7))
    ekf_prior[:4, :4] = 1e-2 * np.eye(4)
    ekf_prior[4:, 4:] = _spd(3, 4, 1e-6)
    aug_prior = _spd(9, 5, 1e-3)
    modes = [
        ADCSMode(name="safe", estimator=AttitudeQUEST()),
        ADCSMode(
            name="ekf", estimator=AttitudeEKF(IDENTITY, np.zeros(3), ekf_prior, NO_NOISE), sensors=OFF
        ),
        ADCSMode(
            name="bias",
            estimator=AugmentedAttitudeMEKF(
                IDENTITY, np.zeros(3), aug_prior, NO_NOISE, sensor_bias_psd=1e-30,
                initial_sensor_bias=np.array([1e-4, -2e-4, 3e-4]),
            ),
            sensors=OFF,
        ),
        ADCSMode(
            name="fine",
            estimator=AttitudeMEKF(IDENTITY, np.zeros(3), _spd(6, 6, 1e-2), NO_NOISE),
            sensors=OFF,
        ),
    ]
    # A gyro noise of 1e-12 rad/s keeps the rate QUEST hands over at zero.
    sensors = [_magnetometer(), *_cube(), _gyroscope(1e-12, estimate_bias=True)]
    fields = _run(
        sensors, modes, [(3.0, "ekf"), (5.0, "bias"), (7.0, "fine")], _state(Q0), 9.0, backend, solver,
        estimated_sensor_biases=True,
    )
    mode = fields["adcs_mode"][:, 0].astype(int)
    np.testing.assert_array_equal(mode, [0, 0, 0, 1, 1, 2, 2, 3, 3, 3])
    recorded = np.asarray(fields["estimated_covariance"])
    assert recorded.shape == (10, 81)
    sizes = (6, 7, 9, 6)
    carried = np.zeros((6, 6))
    carried[:3, :3] = _quest_block(fields, 2)
    carried[3:, 3:] = ekf_prior[4:, 4:]
    for tick in range(10):
        n = sizes[mode[tick]]
        # Each row holds its estimator's covariance, NaN after its n^2 entries.
        assert np.all(np.isnan(recorded[tick, n * n :]))
        biases = np.asarray(fields["estimated_sensor_biases"][tick])
        assert np.all(np.isfinite(biases)) == (mode[tick] == 2)
        if tick < 3:
            continue
        p = recorded[tick, : n * n].reshape(n, n)
        assert np.all(np.isfinite(p))
        if n == 7:
            p = _tangent(p, np.asarray(fields["estimated_attitude"][tick]))
        expected = _predict(carried, tick - 2)
        _assert_close(p[:6, :6], expected, rtol=1e-4)
        if n == 9:
            _assert_close(p[6:, 6:], aug_prior[6:, 6:])
            assert np.max(np.abs(p[:6, 6:])) < 1e-9 * np.max(np.abs(expected))
            np.testing.assert_allclose(biases, [1e-4, -2e-4, 3e-4], rtol=1e-9)
        assert _angle(fields["estimated_attitude"][tick], fields["estimated_attitude"][2]) < 1e-7


@pytest.mark.parametrize(("backend", "solver"), RUNS)
def test_same_estimator_in_two_modes_resets_only_when_asked(backend: str, solver: str) -> None:
    # One MEKF object in three modes. Entering "b" changes nothing; entering
    # "c" (reset_estimator=True) reloads the prior, then predicts one tick.
    prior = _spd(6, 7, 1e-3)
    mekf = AttitudeMEKF(Q0, np.zeros(3), prior, NO_NOISE)
    modes = [
        ADCSMode(name="a", estimator=mekf, sensors=OFF),
        ADCSMode(name="b", estimator=mekf, sensors=OFF),
        ADCSMode(name="c", estimator=mekf, sensors=OFF, reset_estimator=True),
    ]
    fields = _run([_magnetometer(), *_cube()], modes, [(3.0, "b"), (6.0, "c")], _state(Q0), 8.0, backend, solver)
    np.testing.assert_array_equal(fields["adcs_mode"][:, 0], [0] * 3 + [1] * 3 + [2] * 3)
    covariances = _covariances(fields)
    for tick in range(6):
        _assert_close(covariances[tick], _predict(prior, tick))
    for tick in range(6, 9):
        _assert_close(covariances[tick], _predict(prior, tick - 5))


@pytest.mark.parametrize(("backend", "solver"), RUNS)
@pytest.mark.parametrize("reset", [False, True])
def test_ekf_after_idle_keeps_tangent_prior(backend: str, solver: str, reset: bool) -> None:
    # At a half-turn about x the old q_x variance is entirely radial.
    # The three body-axis variances must survive the change of mean.
    held = np.array([0.0, 1.0, 0.0, 0.0])
    prior = np.diag([0.0, 0.001, 0.002, 0.003, 0.0, 0.0, 0.0])
    modes = [
        ADCSMode(name="on", estimator=AttitudeMEKF(held, np.zeros(3), np.eye(6), NO_NOISE), sensors=OFF),
        ADCSMode(name="idle"),
        ADCSMode(
            name="again",
            estimator=AttitudeEKF(IDENTITY, np.zeros(3), prior, NO_NOISE),
            sensors=OFF,
            reset_estimator=reset,
        ),
    ]
    fields = _run(
        [_magnetometer(), *_cube()], modes, [(1.0, "idle"), (2.0, "again")], _state(held), 2.0, backend, solver
    )
    np.testing.assert_array_equal(fields["adcs_mode"][:, 0], [0, 1, 2])
    q = fields["estimated_attitude"][-1]
    assert _angle(q, IDENTITY if reset else held) < 1e-9
    p = _covariances(fields, 7)[-1]
    _assert_close(_tangent(p, q)[:3, :3], np.diag([0.004, 0.008, 0.012]))
    np.testing.assert_allclose(q @ p[:4], 0.0, atol=1e-14)


@pytest.mark.parametrize(("backend", "solver"), RUNS)
def test_resume_after_a_mode_without_estimator(backend: str, solver: str) -> None:
    # MEKF, three ticks without an estimator, then another MEKF. The rows
    # without an estimator are NaN. The second MEKF takes the held attitude
    # and its own prior covariance, and predicts over one tick, not over the
    # time since the last update.
    first = _spd(6, 8, 1e-3)
    second = _spd(6, 9, 1e-2)
    modes = [
        ADCSMode(name="on", estimator=AttitudeMEKF(Q0, np.zeros(3), first, NO_NOISE), sensors=OFF),
        ADCSMode(name="idle"),
        ADCSMode(
            name="again", estimator=AttitudeMEKF(IDENTITY, np.zeros(3), second, NO_NOISE), sensors=OFF
        ),
    ]
    fields = _run(
        [_magnetometer(), *_cube()], modes, [(3.0, "idle"), (6.0, "again")], _state(Q0), 8.0, backend, solver
    )
    np.testing.assert_array_equal(fields["adcs_mode"][:, 0], [0] * 3 + [1] * 3 + [2] * 3)
    covariances = _covariances(fields)
    assert np.all(np.isnan(np.asarray(fields["estimated_attitude"])[3:6]))
    assert np.all(np.isnan(covariances[3:6]))
    for tick in range(3):
        _assert_close(covariances[tick], _predict(first, tick))
    for tick in range(6, 9):
        _assert_close(covariances[tick], _predict(second, tick - 5))
        assert _angle(fields["estimated_attitude"][tick], Q0) < 1e-9


@pytest.mark.parametrize("backend", BACKENDS)
def test_split_switches_on_unrecorded_sensor_ticks(backend: str) -> None:
    # Sample every 2 s and save every 3 s. The first saved sample after
    # t=0 must reflect both the idle interval at 2 s and the switch at 4 s.
    prior = _spd(6, 10, 1e-3)
    tracker = AttitudeMEKF(IDENTITY, np.zeros(3), prior, NO_NOISE)
    machine = ADCSStateMachine(
        initial="start",
        modes=[
            ADCSMode(name="start", estimator=AttitudeMEKF(Q0, np.zeros(3), np.eye(6), NO_NOISE)),
            ADCSMode(name="idle"),
            ADCSMode(name="track", estimator=tracker),
            ADCSMode(name="reset", estimator=tracker, reset_estimator=True),
        ],
        timeline=[(2.0, "idle"), (4.0, "track"), (8.0, "reset")],
    )
    result = simulate(
        Satellite(SatelliteGeometry(4.0, np.eye(3)), ADCSSubsystem(N=2, state_machine=machine)),
        Environment(),
        DynamicsConfig(forces=[], torques=[]),
        _state(IDENTITY),
        _solver("split", 12.0),
        backend=backend,
        resultsformat=ResultsFormat(N=3, estimated_attitude=True, estimated_covariance=True),
    ).satellites["sat_000"]
    np.testing.assert_array_equal(result.times_s, [0, 3, 6, 9, 12])
    assert np.isnan(result.estimated_attitude[1::2]).all()
    assert np.isnan(result.estimated_covariance[1::2]).all()
    np.testing.assert_allclose(result.estimated_attitude[::2], [Q0, Q0, IDENTITY], atol=1e-12)
    # Two predictions at 4 and 6 s after the gap, three after reset at 8 s.
    cov = result.estimated_covariance.reshape(-1, 6, 6)
    _assert_close(cov[2], _predict(prior, 4))
    _assert_close(cov[4], _predict(prior, 6))


@pytest.mark.parametrize("backend", BACKENDS)
def test_mekf_error_after_the_switch_matches_its_covariance(backend: str) -> None:
    # Noisy magnetometer, coarse Sun cube and gyro, tumbling. QUEST runs for
    # 5 s, then a MEKF configured with a small prior (0.01 rad^2 would also
    # do: the carried covariance replaces it). Over 16 noise seeds the MEKF
    # error stays near the QUEST error, and its normalized estimation error
    # squared stays near 3 (three degrees of freedom): the carried covariance
    # describes the carried attitude.
    switch, last = 5, 10
    sensors = [_magnetometer(), *_cube(1e-6), _gyroscope()]
    nees, errors, quest_errors, traces = [], [], [], []
    for seed in range(16):
        modes = [
            ADCSMode(name="safe", estimator=AttitudeQUEST()),
            ADCSMode(
                name="fine",
                estimator=AttitudeMEKF(IDENTITY, np.zeros(3), np.eye(6) * 1e-10, 1e-12),
            ),
        ]
        fields = _run(
            sensors, modes, [(float(switch), "fine")], _state(Q0, (0.0, 0.0, 0.02)), float(last),
            backend, seed=seed,
        )
        covariances = _covariances(fields)
        quest_errors.append(_angle(fields["estimated_attitude"][switch - 1], fields["satellite_attitude"][switch - 1]))
        traces.append((np.trace(covariances[switch - 1][:3, :3]), np.trace(covariances[switch][:3, :3])))
        for tick in range(switch, last + 1):
            e = _error_vector(fields["estimated_attitude"][tick], fields["satellite_attitude"][tick])
            errors.append(np.linalg.norm(e))
            nees.append(float(e @ np.linalg.solve(covariances[tick][:3, :3], e)))
    traces = np.array(traces)
    # The first MEKF covariance is of the order of QUEST's, far above the
    # configured 3e-10 rad^2 prior.
    assert np.all(traces[:, 1] > 1e3 * 3e-10)
    assert np.all(traces[:, 1] <= traces[:, 0])
    assert max(errors) < 3.0 * max(quest_errors)
    # 96 samples of a chi-square with 3 degrees of freedom (correlated in
    # time within a seed): the mean stays within a factor of two of 3.
    assert 1.5 < np.mean(nees) < 6.0


@pytest.mark.parametrize(("backend", "solver"), RUNS)
@pytest.mark.parametrize("kind", [AttitudeQUEST, AttitudeTRIAD, AttitudeREQUEST])
@pytest.mark.parametrize("backup", [False, True])
def test_saturated_gyro_handoff(backend: str, solver: str, kind: type, backup: bool) -> None:
    # The final gyro clips on one axis. The preceding one can see the full spin.
    spin = np.array([0.0, 0.0, np.deg2rad(300.0)])
    limit = np.deg2rad(250.0)
    prior_rate = np.array([0.0, 0.0, -0.125])
    prior = np.diag([0.1] * 3 + [1e-6] * 3)
    modes = [
        ADCSMode(name="acquire", estimator=kind()),
        ADCSMode(
            name="track",
            estimator=AttitudeMEKF(IDENTITY, prior_rate, prior, NO_NOISE),
            sensors={"*": False},
        ),
    ]
    gyros = [
        Gyroscope(np.zeros(3), IDENTITY, IDENTITY, bound, np.eye(3) * 1e-24, np.zeros(3))
        for bound in ([2 * limit, limit] if backup else [limit])
    ]
    fields = _run(
        [_magnetometer(), *_cube(), *gyros],
        modes,
        [(DT, "track")],
        _state(Q0, spin),
        DT,
        backend,
        solver,
        gyroscope_reading=True,
    )
    assert fields["gyroscope_reading"][0, -1] == pytest.approx(limit)
    assert _angle(fields["estimated_attitude"][0], Q0) < 0.05
    if backup:
        np.testing.assert_allclose(fields["estimated_rate"][0], spin, atol=1e-10)
    else:
        assert np.isnan(fields["estimated_rate"][0]).all()
    np.testing.assert_allclose(
        fields["estimated_rate"][1], spin if backup else prior_rate, atol=1e-10
    )
    # The spin-axis rate is constant. The transverse dynamics can change their covariance.
    assert _covariances(fields)[1, 5, 5] == pytest.approx(prior[5, 5], abs=1e-15)
