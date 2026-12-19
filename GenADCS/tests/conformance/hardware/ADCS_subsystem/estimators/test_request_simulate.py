"""Conformance: recursive QUEST (REQUEST) inside simulate() on every backend.

The satellites are built from the public Python API and handed to
``simulate(backend=...)``. Every expected value is computed here with numpy
from the recorded sensor readings and the true attitude, never from another
backend or from GenADCS estimator code:

- REQUEST (I. Y. Bar-Itzhack, "REQUEST: A Recursive QUEST Algorithm for
  Sequential Attitude Determination," Journal of Guidance, Control, and
  Dynamics 19(5), 1996, pp. 1034-1038, doi:10.2514/3.21742) with an exact
  gyro holds the Wahba optimum of every direction received so far, turned
  into today's body frame, a direction ``age`` ticks old weighing
  ``rho^age / sigma^2``. The expected attitude is a hand-written SVD Wahba
  solution over those directions, turned with the true attitude history; a
  direction's reference is its noise-free reading turned back with the true
  attitude.
- Its covariance is ``F^-1 U F^-1`` with
  ``F = sum rho^age (I - b b^T) / sigma^2`` and
  ``U = sum rho^(2 age) (I - b b^T) / sigma^2``; for ``rho = 1`` this is the
  Shuster-Oh covariance of all the directions.
- With noisy sensors and a noisy gyro the error against the true attitude is
  compared with a single-frame SVD Wahba solution of the same readings and
  with the recorded covariance (normalized estimation error squared, three
  degrees of freedom).
- A direction's sigma comes from its sensor's noise: ``std / |B|`` for an
  isotropic magnetometer, and the 1e-6 rad floor for a noise-free one.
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
    AttitudeMEKF,
    AttitudeQUEST,
    AttitudeREQUEST,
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
RUNS = tuple((backend, solver) for backend in BACKENDS for solver in ("split", "rk4", "dop853"))
JD0 = 2_461_000.5
DT = 1.0
Q0 = np.array([0.8, 0.3, -0.4, 0.33]) / np.linalg.norm([0.8, 0.3, -0.4, 0.33])
SPIN = (0.0, 0.0, 0.02)  # rad/s about the symmetry axis: a constant rate
AT_REST = (0.0, 0.0, 0.0)
MAG_STD = 1e-7  # T, isotropic: about 3e-3 rad of direction noise
SIGMA_FLOOR = 1e-6  # rad: the sigma of a noise-free direction
EXACT = 1e-12  # rad/s: a gyro that measures the rate exactly
CUBE = ([1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1])
OFF = {"*": False}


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


def _rot(q: np.ndarray) -> np.ndarray:
    """Matrix taking inertial components to body components for attitude ``q``."""
    q = np.asarray(q, dtype=float) / np.linalg.norm(q)
    s, v = q[0], q[1:]
    k = np.array([[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]])
    return (s * s - v @ v) * np.eye(3) + 2.0 * np.outer(v, v) + 2.0 * s * k


def _log(matrix: np.ndarray) -> np.ndarray:
    """Rotation vector of a rotation matrix."""
    angle = math.acos(min(1.0, max(-1.0, (np.trace(matrix) - 1.0) / 2.0)))
    axis = np.array(
        [matrix[2, 1] - matrix[1, 2], matrix[0, 2] - matrix[2, 0], matrix[1, 0] - matrix[0, 1]]
    )
    return 0.5 * axis if angle < 1e-8 else axis * angle / (2.0 * math.sin(angle))


def _unit(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=float)
    return v / np.linalg.norm(v)


def _cube_sun(row: np.ndarray) -> np.ndarray:
    # A face turned away from the Sun reads 0 (Python, Rust) or NaN (C++).
    row = np.nan_to_num(np.asarray(row, dtype=float), nan=0.0)
    return _unit(np.array([row[0] - row[1], row[2] - row[3], row[4] - row[5]]))


def _wahba_by_hand(bodies: np.ndarray, references: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Reference-to-body DCM minimizing Wahba's loss, by SVD."""
    u, _, vt = np.linalg.svd((weights[:, None] * bodies).T @ references)
    return u @ np.diag([1.0, 1.0, np.linalg.det(u) * np.linalg.det(vt)]) @ vt


class History:
    """Every direction of a run: measured, reference, sigma and tick."""

    def __init__(self, fields: dict, sun: bool = True) -> None:
        self.truth = [_rot(q) for q in fields["satellite_attitude"]]
        self.measured: list[np.ndarray] = []
        self.reference: list[np.ndarray] = []
        self.sigma: list[float] = []
        self.tick: list[int] = []
        for tick, attitude in enumerate(self.truth):
            mag = np.asarray(fields["magnetometer_reading"][tick])
            if not np.all(np.isfinite(mag)):
                continue  # the sensors are switched off in this mode
            clean = np.asarray(fields["magnetometer_clean"][tick])
            self._add(tick, _unit(mag), attitude.T @ _unit(clean), MAG_STD / np.linalg.norm(mag))
            if sun:
                # A noise-free cube: the reading is the true Sun direction.
                body = _cube_sun(fields["coarse_sun_sensor_reading"][tick])
                self._add(tick, body, attitude.T @ body, SIGMA_FLOOR)

    def _add(self, tick: int, measured: np.ndarray, reference: np.ndarray, sigma: float) -> None:
        self.measured.append(measured)
        self.reference.append(reference)
        self.sigma.append(sigma)
        self.tick.append(tick)

    def expected(self, now: int, rho: float, since: int = 0) -> tuple[np.ndarray, np.ndarray]:
        """Attitude matrix and covariance from the directions of ticks ``since..now``."""
        rows = [i for i, t in enumerate(self.tick) if since <= t <= now]
        ages = np.array([now - self.tick[i] for i in rows])
        # Turn every measured direction into today's body frame.
        bodies = np.array(
            [self.truth[now] @ self.truth[self.tick[i]].T @ self.measured[i] for i in rows]
        )
        references = np.array([self.reference[i] for i in rows])
        weights = rho**ages / np.array([self.sigma[i] for i in rows]) ** 2
        attitude = _wahba_by_hand(bodies, references, weights)
        information = sum(w * (np.eye(3) - np.outer(b, b)) for w, b in zip(weights, bodies))
        spread = sum(
            w * rho**age * (np.eye(3) - np.outer(b, b)) for w, age, b in zip(weights, ages, bodies)
        )
        inverse = np.linalg.inv(information)
        return attitude, inverse @ spread @ inverse


# ----------------------------------------------------------------- scenario
def _magnetometer(std: float = MAG_STD) -> Magnetometer:
    return Magnetometer(np.zeros(3), IDENTITY, IDENTITY, 1.0, np.eye(3) * std**2, np.zeros(3))


def _gyroscope(std: float = EXACT) -> Gyroscope:
    return Gyroscope(np.zeros(3), IDENTITY, IDENTITY, 1.0, np.eye(3) * std**2, np.zeros(3))


def _cube(variance: float = 1e-30) -> list:
    return [
        CoarseSunSensor(
            np.zeros(3), IDENTITY, IDENTITY, np.asarray(n, float), 1.0, 10.0, variance, 0.0, np.pi / 2
        )
        for n in CUBE
    ]


def _state(q: np.ndarray, rate=SPIN) -> State:
    radius = 6_878_137.0
    speed = math.sqrt(3.986004418e14 / radius)
    pos = radius * _sun_direction(JD0)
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
    adcs: ADCSSubsystem, state: State, tf: float, backend: str, solver: str = "rk4", seed: int = 3
) -> dict:
    result = simulate(
        Satellite(SatelliteGeometry(4.0, np.diag([0.035, 0.035, 0.008]), []), adcs),
        Environment(planetary_body=Earth(), magnetic_field=IGRF14(), ephemeris=DE421()),
        DynamicsConfig(forces=[], torques=[]),
        state,
        _solver(solver, tf),
        onboard_inputs=OnboardInputs(orbit="ideal"),
        backend=backend,
        seed=seed,
        resultsformat=ResultsFormat(
            N=1,
            satellite_attitude=True,
            estimated_attitude=True,
            estimated_rate=True,
            estimated_covariance=True,
            magnetometer_reading=True,
            magnetometer_clean=True,
            coarse_sun_sensor_reading=True,
            coarse_sun_sensor_clean=True,
        ),
    )
    return result.satellites["sat_000"].fields


def _covariances(fields: dict) -> np.ndarray:
    return np.asarray(fields["estimated_covariance"])[:, :36].reshape(-1, 6, 6)


def _assert_close(actual: np.ndarray, expected: np.ndarray, rtol: float) -> None:
    np.testing.assert_allclose(actual, expected, rtol=rtol, atol=rtol * np.max(np.abs(expected)))


# ----------------------------------------------------------------- tests
@pytest.mark.parametrize(("backend", "solver"), RUNS)
@pytest.mark.parametrize("rho", (1.0, 0.9))
def test_request_is_the_wahba_solution_of_all_directions(backend: str, solver: str, rho: float) -> None:
    # A noisy magnetometer, a noise-free Sun cube and an exact gyro on a
    # satellite in steady spin. Each tick REQUEST must equal the Wahba optimum
    # of every direction so far (weights rho^age / sigma^2), and record
    # F^-1 U F^-1. The first tick is single-frame QUEST.
    adcs = ADCSSubsystem(
        sensors=[_magnetometer(), *_cube(), _gyroscope()], estimator=AttitudeREQUEST(rho)
    )
    fields = _run(adcs, _state(Q0), 30.0, backend, solver)
    history = History(fields)
    covariances = _covariances(fields)
    for tick in range(31):
        attitude, covariance = history.expected(tick, rho)
        estimate = _rot(fields["estimated_attitude"][tick])
        assert np.linalg.norm(_log(estimate @ attitude.T)) < 1e-6
        _assert_close(covariances[tick][:3, :3], covariance, rtol=1e-4)
        # The rate is the gyro reading; REQUEST has no rate covariance.
        np.testing.assert_allclose(fields["estimated_rate"][tick], SPIN, atol=1e-9)
        np.testing.assert_array_equal(covariances[tick][3:, :], 0.0)
        np.testing.assert_array_equal(covariances[tick][:, 3:], 0.0)
    # The memory matters. The magnetometer alone fixes the rotation about the
    # Sun line, so 31 ticks shrink the covariance by 31 with rho = 1 and by
    # (1 + rho) / (1 - rho) = 19 with rho = 0.9.
    single = np.trace(history.expected(30, rho, since=30)[1])
    assert np.trace(covariances[30][:3, :3]) < (0.05 if rho == 1.0 else 0.1) * single


@pytest.mark.parametrize("backend", BACKENDS)
def test_request_resolves_a_lone_magnetometer_once_the_field_has_turned(backend: str) -> None:
    # No Sun sensor. QUEST never has two directions; REQUEST resolves once the
    # field has turned along the orbit, and then matches the Wahba optimum of
    # every magnetometer direction so far.
    sensors = [_magnetometer(), _gyroscope()]
    fields = _run(ADCSSubsystem(sensors=sensors, estimator=AttitudeREQUEST()), _state(Q0), 150.0, backend)
    history = History(fields, sun=False)
    covariances = _covariances(fields)[:, :3, :3]
    resolved = np.all(np.isfinite(covariances), axis=(1, 2))
    first = int(np.argmax(resolved))
    # Not on the first ticks, then for good.
    assert 5 < first < 120
    assert np.all(resolved[first:])
    assert np.all(np.isnan(covariances[:first]))
    for tick in range(first):
        np.testing.assert_array_equal(fields["estimated_attitude"][tick], IDENTITY)
    for tick in (first, 100, 150):
        attitude, covariance = history.expected(tick, 1.0)
        estimate = _rot(fields["estimated_attitude"][tick])
        # The weakest axis is barely observable at first, so the solution is
        # less well conditioned there.
        assert np.linalg.norm(_log(estimate @ attitude.T)) < 1e-5
        _assert_close(covariances[tick], covariance, rtol=1e-3)
    error = _log(history.truth[150] @ _rot(fields["estimated_attitude"][150]).T)
    assert np.linalg.norm(error) < 0.05
    assert error @ np.linalg.solve(covariances[150], error) < 25.0
    # Single-frame QUEST on the same sensors: no attitude at all.
    quest = _run(ADCSSubsystem(sensors=sensors, estimator=AttitudeQUEST()), _state(Q0), 150.0, backend)
    assert np.all(np.isnan(_covariances(quest)[:, :3, :3]))


@pytest.mark.parametrize("backend", BACKENDS)
def test_request_never_resolves_one_inertial_direction(backend: str) -> None:
    # Only the Sun, with noisy sensors and a noisy gyro: the rotation about
    # the Sun line stays unknown however long the memory, so there is no
    # solution, although noise makes the information matrix invertible.
    adcs = ADCSSubsystem(sensors=[*_cube(1e-6), _gyroscope(1e-5)], estimator=AttitudeREQUEST())
    fields = _run(adcs, _state(Q0, (0.01, -0.02, 0.015)), 200.0, backend)
    assert np.all(np.isnan(_covariances(fields)[:, :3, :3]))
    for q in fields["estimated_attitude"]:
        np.testing.assert_array_equal(q, IDENTITY)


@pytest.mark.parametrize(("backend", "solver"), RUNS)
@pytest.mark.parametrize("bias_z", (0.0, 1e-3))
def test_request_gyro_error_cannot_fake_a_second_inertial_direction(
    backend: str, solver: str, bias_z: float
) -> None:
    # A stationary satellite sees one inertially fixed direction (the Sun; in
    # 2 s it moves about 4e-7 rad, far below the 1e-6 rad sigma floor of the
    # noise-free cube) through a gyro with noise 1e-3 rad/s and, in the
    # second case, a z bias of 1e-3 rad/s. The gyro turns the memory by up to
    # 1e-3 rad per tick, which makes the body vectors look independent, but
    # the inertial references span one direction: the rotation about the Sun
    # line is unobservable, so no tick may report a solution. Before the fix
    # the bias gave a covariance of a few 1e-9 rad^2 on two axes.
    gyro = Gyroscope(
        np.zeros(3), IDENTITY, IDENTITY, 1.0, np.eye(3) * 1e-6, np.array([0.0, 0.0, bias_z])
    )
    adcs = ADCSSubsystem(sensors=[*_cube(), gyro], estimator=AttitudeREQUEST())
    fields = _run(adcs, _state(Q0, AT_REST), 2.0, backend, solver)
    assert np.all(np.isnan(_covariances(fields)[:, :3, :3]))
    for q in fields["estimated_attitude"]:
        np.testing.assert_array_equal(q, IDENTITY)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("rho", (1.0, 0.9))
def test_request_error_matches_its_covariance_and_beats_one_frame(backend: str, rho: float) -> None:
    # Noisy magnetometer, Sun cube and gyro, steady spin, 20 seeds. The error
    # against the true attitude matches the recorded covariance (NEES near 3)
    # and is well below that of a single-frame Wahba solution of the last
    # tick's readings.
    sensors = [_magnetometer(), *_cube(1e-6), _gyroscope(1e-4)]
    last = 30
    nees, request_sq, single_sq = [], [], []
    for seed in range(20):
        fields = _run(
            ADCSSubsystem(sensors=sensors, estimator=AttitudeREQUEST(rho)), _state(Q0), float(last),
            backend, seed=seed,
        )
        covariances = _covariances(fields)[:, :3, :3]
        truth = [_rot(q) for q in fields["satellite_attitude"]]
        for tick in (10, 20, 30):
            error = _log(truth[tick] @ _rot(fields["estimated_attitude"][tick]).T)
            nees.append(float(error @ np.linalg.solve(covariances[tick], error)))
        request_sq.append(np.sum(_log(truth[last] @ _rot(fields["estimated_attitude"][last]).T) ** 2))
        # One frame by hand: the cube Sun direction (1e-3 of noise on a unit
        # signal) and the magnetometer, references from the true attitude.
        mag = np.asarray(fields["magnetometer_reading"][last])
        sun = _cube_sun(fields["coarse_sun_sensor_reading"][last])
        bodies = np.array([sun, _unit(mag)])
        references = np.array(
            [
                truth[last].T @ _cube_sun(fields["coarse_sun_sensor_clean"][last]),
                truth[last].T @ _unit(fields["magnetometer_clean"][last]),
            ]
        )
        weights = 1.0 / np.array([1e-3, MAG_STD / np.linalg.norm(mag)]) ** 2
        single = _wahba_by_hand(bodies, references, weights)
        single_sq.append(np.sum(_log(truth[last] @ single.T) ** 2))
    # 60 samples of a chi-square with 3 degrees of freedom, correlated within
    # a seed: the mean stays within a factor of two of 3.
    assert 1.5 < np.mean(nees) < 6.0
    ratio = np.mean(request_sq) / np.mean(single_sq)
    # About 1/31 with rho = 1 and (1 - rho) / (1 + rho) = 1/19 with rho = 0.9.
    assert ratio < 0.25


@pytest.mark.parametrize(("backend", "solver"), RUNS)
def test_request_history_follows_estimator_identity(backend: str, solver: str) -> None:
    # Use the subsystem estimator, reuse it in two modes, then select a
    # different instance with identical settings. Only the last switch
    # starts a new observation history.
    request = AttitudeREQUEST()
    machine = ADCSStateMachine(
        initial="default",
        modes=[
            ADCSMode(name="default"),
            ADCSMode(name="a", estimator=request),
            ADCSMode(name="b", estimator=request),
            ADCSMode(name="c", estimator=AttitudeREQUEST()),
        ],
        timeline=[(2.0, "a"), (3.0, "b"), (4.0, "c")],
    )
    adcs = ADCSSubsystem(
        sensors=[_magnetometer(), *_cube()], estimator=request, state_machine=machine
    )
    fields = _run(adcs, _state(Q0, AT_REST), 5.0, backend, solver)
    history = History(fields)
    for tick, covariance in enumerate(_covariances(fields)):
        expected = history.expected(tick, 1.0, since=0 if tick < 4 else 4)[1]
        _assert_close(covariance[:3, :3], expected, rtol=1e-4)


@pytest.mark.parametrize(("backend", "solver"), RUNS)
def test_request_in_a_state_machine_hands_over_and_restarts_empty(backend: str, solver: str) -> None:
    # REQUEST for 10 s, a MEKF that only predicts for 4 s, then REQUEST again
    # (the same object), on a satellite at rest.
    #   - The MEKF takes REQUEST's attitude block (the covariance of all ten
    #     ticks) and keeps its own rate block, as after QUEST.
    #   - Back in REQUEST the memory starts empty: the first covariance is
    #     that of one tick, not of eleven.
    prior = np.diag([1e-2] * 3 + [1e-10] * 3)
    request = AttitudeREQUEST()
    machine = ADCSStateMachine(
        initial="acquire",
        modes=[
            ADCSMode(name="acquire", estimator=request),
            ADCSMode(
                name="fine", estimator=AttitudeMEKF(IDENTITY, np.zeros(3), prior, 1e-20), sensors=OFF
            ),
            ADCSMode(name="again", estimator=request, sensors={"*": True}),
        ],
        timeline=[(10.0, "fine"), (14.0, "again")],
    )
    adcs = ADCSSubsystem(sensors=[_magnetometer(), *_cube()], state_machine=machine)
    fields = _run(adcs, _state(Q0, AT_REST), 18.0, backend, solver)
    history = History(fields)
    covariances = _covariances(fields)
    for tick in range(10):
        _assert_close(covariances[tick][:3, :3], history.expected(tick, 1.0)[1], rtol=1e-4)
    carried = history.expected(9, 1.0)[1]
    for tick in range(10, 14):
        # One tick of prediction adds dt^2 times the rate block (1e-10).
        expected = carried + (tick - 9) ** 2 * 1e-10 * np.eye(3)
        _assert_close(covariances[tick][:3, :3], expected, rtol=1e-4)
        estimate = _rot(fields["estimated_attitude"][tick])
        assert np.linalg.norm(_log(estimate @ _rot(fields["estimated_attitude"][9]).T)) < 1e-9
    for tick in range(14, 19):
        _assert_close(
            covariances[tick][:3, :3], history.expected(tick, 1.0, since=14)[1], rtol=1e-4
        )
        np.testing.assert_array_equal(covariances[tick][3:, :], 0.0)


@pytest.mark.parametrize("backend", BACKENDS)
def test_request_weights_need_one_weight_per_sensor(backend: str) -> None:
    adcs = ADCSSubsystem(
        sensors=[_magnetometer(), *_cube(), _gyroscope()],
        estimator=AttitudeREQUEST(weights=np.array([1.0, 2.0])),
    )
    with pytest.raises(ValueError, match="one weight per ADCS sensor"):
        _run(adcs, _state(Q0), 2.0, backend)
