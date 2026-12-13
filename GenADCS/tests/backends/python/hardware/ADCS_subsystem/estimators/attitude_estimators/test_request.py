"""Recursive QUEST (REQUEST) kernel against theory (Python backend).

``step_request`` is driven tick by tick with readings made here from a truth
written in numpy (constant body rate, Rodrigues' formula). Expected values
come from a hand-written SVD Wahba solver over every direction received so
far, from the information sums written out here, and from the true attitude;
never from the code under test.

Conventions: scalar-first quaternion inertial to body, left error
``q_true = Exp(e) (x) q``, kinematics ``A(t + dt) = exp(-[w x] dt) A(t)``.
"""

from typing import Any, cast

import numpy as np
import pytest

from GenADCS.backends.python.environment import Environment
from GenADCS.backends.python.environment.ephemeris import EphemerisModel
from GenADCS.backends.python.hardware.ADCS_subsystem import AttitudeQUEST, AttitudeREQUEST
from GenADCS.backends.python.hardware.ADCS_subsystem.estimator.attitude_estimator.attitude_determination import (
    REQUEST_MEMORY_SIZE,
    step_determination,
    step_request,
)
from GenADCS.backends.python.hardware.ADCS_subsystem.estimator.runtime import (
    EST_REQUEST,
    EstimatorTable,
    new_estimator_work,
    prepare_estimator,
    prepare_ukf_params,
    switch_estimator,
)
from GenADCS.backends.python.hardware.ADCS_subsystem.sensors import (
    CoarseSunSensor,
    Gyroscope,
    Magnetometer,
    Sensor,
)
from GenADCS.backends.python.hardware.ADCS_subsystem.sensors.sensor_sampling import (
    prepare_sensors,
)

IDENTITY = np.array([1.0, 0.0, 0.0, 0.0])
FIELD = np.array([2.0e-5, -1.0e-5, 3.0e-5])  # T
SUN = np.array([0.6, -0.48, 0.64])  # unit, satellite to Sun
FIELD_NORM = float(np.linalg.norm(FIELD))
CSS_STD = 1e-4
NORMALS = np.vstack((np.eye(3), -np.eye(3)))
NO_WEIGHTS = np.ones(0)


def _skew(v: np.ndarray) -> np.ndarray:
    return np.array([[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]])


def _rodrigues(v: np.ndarray) -> np.ndarray:
    angle = np.linalg.norm(v)
    if angle == 0.0:
        return np.eye(3)
    k = _skew(v / angle)
    return np.eye(3) + np.sin(angle) * k + (1.0 - np.cos(angle)) * k @ k


def _rotation(q: np.ndarray) -> np.ndarray:
    """Inertial-to-body matrix of a scalar-first quaternion."""
    w, v = q[0], q[1:]
    return (w * w - v @ v) * np.eye(3) + 2 * np.outer(v, v) + 2 * w * _skew(v)


def _log(matrix: np.ndarray) -> np.ndarray:
    angle = np.arccos(np.clip((np.trace(matrix) - 1.0) / 2.0, -1.0, 1.0))
    axis = np.array(
        [matrix[2, 1] - matrix[1, 2], matrix[0, 2] - matrix[2, 0], matrix[1, 0] - matrix[0, 1]]
    )
    return 0.5 * axis if angle < 1e-8 else axis * angle / (2.0 * np.sin(angle))


def _error(q: np.ndarray, attitude: np.ndarray) -> np.ndarray:
    """Body-frame rotation vector from the estimate to the true attitude."""
    return _log(attitude @ _rotation(q).T)


def _wahba(bodies: np.ndarray, references: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Reference-to-body DCM minimizing Wahba's loss, by SVD."""
    u, _, vt = np.linalg.svd((weights[:, None] * bodies).T @ references)
    return u @ np.diag([1.0, 1.0, np.linalg.det(u) * np.linalg.det(vt)]) @ vt


def _config(gyro_std: float, mag_std: float, css: bool) -> tuple:
    objects: list[Any] = [
        Gyroscope(np.zeros(3), IDENTITY, IDENTITY, 10.0, gyro_std**2 * np.eye(3), np.zeros(3)),
        Magnetometer(np.zeros(3), IDENTITY, IDENTITY, 1.0, mag_std**2 * np.eye(3), np.zeros(3)),
    ]
    if css:
        objects += [
            CoarseSunSensor(np.zeros(3), IDENTITY, IDENTITY, n, 1.0, 10.0, CSS_STD**2, 0.0, np.pi / 2)
            for n in NORMALS
        ]
    config = prepare_sensors(
        cast(list[Sensor], objects),
        Environment(magnetic_field=cast(Any, object()), ephemeris=cast(EphemerisModel, object())),
    )
    assert list(config[9]) == [0, 3, *range(6, 6 + (6 if css else 0))]
    return config


def _readings(rng, attitude, rate, field, gyro_std, mag_std, css: bool) -> np.ndarray:
    values = [
        rate + gyro_std * rng.standard_normal(3),
        attitude @ field + mag_std * rng.standard_normal(3),
    ]
    if css:
        values.append(np.maximum(NORMALS @ (attitude @ SUN), 0.0) + CSS_STD * rng.standard_normal(6))
    return np.concatenate(values)


def _references(field: np.ndarray) -> np.ndarray:
    return np.vstack((field, SUN, np.zeros(3)))


class Run:
    """A REQUEST state: quaternion, rate, covariance and memory."""

    def __init__(self, rho: float = 1.0) -> None:
        self.q = IDENTITY.copy()
        self.w = np.zeros(3)
        self.p = np.zeros((6, 6))
        self.memory = np.zeros(REQUEST_MEMORY_SIZE)
        self.rho = rho

    def step(self, dt: float, readings: np.ndarray, config: tuple, field: np.ndarray) -> None:
        self.q, self.w, _ = step_request(
            self.q, self.w, self.p, self.memory, self.rho, dt, readings, config,
            _references(field), NO_WEIGHTS,
        )

    @property
    def resolved(self) -> bool:
        return bool(np.all(np.isfinite(self.p[:3, :3])))


def test_constructor_validates() -> None:
    assert AttitudeREQUEST().rho == 1.0
    assert AttitudeREQUEST(0.9, weights=np.array([1.0, 2.0])).weights.tolist() == [1.0, 2.0]
    for bad in (0.0, -0.1, 1.5, np.nan):
        with pytest.raises(ValueError, match="rho"):
            AttitudeREQUEST(bad)
    with pytest.raises(ValueError, match="weights"):
        AttitudeREQUEST(weights=np.array([1.0, -1.0]))
    estimator = AttitudeREQUEST(0.8)
    assert prepare_estimator(estimator)[0] == EST_REQUEST
    params = prepare_ukf_params(estimator)
    assert params[0] == 0.8 and params.size == 4 + REQUEST_MEMORY_SIZE
    assert not np.any(params[1:])


def test_first_tick_is_quest() -> None:
    # An empty memory and one tick of directions: REQUEST is QUEST.
    rng = np.random.default_rng(1)
    config = _config(1e-9, 5e-3 * FIELD_NORM, css=True)
    attitude = _rodrigues(np.array([0.4, -1.1, 0.7]))
    readings = _readings(rng, attitude, np.zeros(3), FIELD, 1e-9, 5e-3 * FIELD_NORM, True)
    run = Run()
    run.step(0.0, readings, config, FIELD)
    p = np.zeros((6, 6))
    q, _, _ = step_determination(
        9, IDENTITY.copy(), np.zeros(3), p, readings, config, _references(FIELD), NO_WEIGHTS
    )
    assert run.resolved
    assert np.linalg.norm(_log(_rotation(run.q) @ _rotation(q).T)) < 1e-9
    np.testing.assert_allclose(run.p[:3, :3], p[:3, :3], rtol=1e-6)
    np.testing.assert_array_equal(run.p[3:, :], 0.0)


@pytest.mark.parametrize("rho", [1.0, 0.9])
def test_matches_the_batch_wahba_solution(rho: float) -> None:
    # A noisy magnetometer whose inertial field turns, on a body turning at a
    # constant rate that an exact gyro measures. After k ticks REQUEST holds
    # the Wahba optimum of every direction so far, turned into today's body
    # frame, with weights rho^age / sigma^2; and its covariance is
    # F^-1 U F^-1 with F = sum rho^age (I - b b^T) / sigma^2 and
    # U = sum rho^(2 age) (I - b b^T) / sigma^2.
    rng = np.random.default_rng(3)
    angle_std = 2e-3
    mag_std = angle_std * FIELD_NORM
    config = _config(1e-12, mag_std, css=False)
    rate = np.array([0.02, -0.01, 0.015])
    axis = np.array([0.3, 0.9, -0.2]) / np.linalg.norm([0.3, 0.9, -0.2])
    initial = _rodrigues(np.array([0.9, 0.2, -0.5]))
    run = Run(rho)
    measured, references, sigmas = [], [], []
    for tick in range(60):
        attitude = _rodrigues(-rate * tick) @ initial
        field = _rodrigues(4e-3 * tick * axis) @ FIELD
        readings = _readings(rng, attitude, rate, field, 0.0, mag_std, False)
        run.step(0.0 if tick == 0 else 1.0, readings, config, field)
        mag = readings[3:6]
        measured.append(mag / np.linalg.norm(mag))
        references.append(field / FIELD_NORM)
        sigmas.append(mag_std / np.linalg.norm(mag))
        if not run.resolved:
            continue
        # Every measured direction in today's body frame (true rotation).
        ages = tick - np.arange(tick + 1)
        bodies = np.array([_rodrigues(-rate * age) @ b for age, b in zip(ages, measured)])
        weights = rho**ages / np.array(sigmas) ** 2
        expected = _wahba(bodies, np.array(references), weights)
        assert np.linalg.norm(_log(_rotation(run.q) @ expected.T)) < 1e-7
        information = sum(w * (np.eye(3) - np.outer(b, b)) for w, b in zip(weights, bodies))
        spread = sum(
            w * rho**age * (np.eye(3) - np.outer(b, b)) for w, age, b in zip(weights, ages, bodies)
        )
        inverse = np.linalg.inv(information)
        covariance = inverse @ spread @ inverse
        np.testing.assert_allclose(
            run.p[:3, :3], covariance, rtol=1e-6, atol=1e-9 * np.max(np.abs(covariance))
        )
    assert run.resolved
    # The estimate is near the truth, at the level its covariance states.
    error = _error(run.q, attitude)
    assert error @ np.linalg.solve(run.p[:3, :3], error) < 25.0


def test_one_fixed_direction_never_resolves() -> None:
    # Only the Sun (inertially fixed), however the body turns and however
    # long: the rotation about the Sun stays unknown, so there is no solution
    # although the noise makes the information matrix invertible.
    rng = np.random.default_rng(4)
    config = _config(1e-5, 1.0, css=True)
    rate = np.array([0.03, 0.02, -0.01])
    initial = _rodrigues(np.array([0.1, 0.2, 0.3]))
    run = Run()
    for tick in range(300):
        attitude = _rodrigues(-rate * tick) @ initial
        readings = _readings(rng, attitude, rate, FIELD, 1e-5, 1.0, True)
        readings[3:6] = np.nan  # no magnetometer
        run.step(0.0 if tick == 0 else 1.0, readings, config, FIELD)
        assert not run.resolved
        np.testing.assert_array_equal(run.q, IDENTITY)
    assert run.memory[1] == 300.0
    assert np.all(np.isfinite(np.linalg.inv(run.memory[11:20].reshape(3, 3))))


def test_noise_reduction_against_single_frame_quest() -> None:
    # A static body seen by a magnetometer and six coarse Sun sensors. With
    # rho = 1 and k ticks of the same geometry, REQUEST's mean squared error
    # is 1/k times that of QUEST on the last tick.
    runs, ticks = 200, 25
    mag_std = 5e-3 * FIELD_NORM
    config = _config(1e-9, mag_std, css=True)
    rng = np.random.default_rng(2024)
    request_sq, quest_sq = [], []
    for _ in range(runs):
        attitude = _rodrigues(rng.standard_normal(3) * 1.5)
        run = Run()
        for tick in range(ticks):
            readings = _readings(rng, attitude, np.zeros(3), FIELD, 1e-9, mag_std, True)
            run.step(0.0 if tick == 0 else 1.0, readings, config, FIELD)
        single, _, _ = step_determination(
            9, IDENTITY.copy(), np.zeros(3), np.zeros((6, 6)), readings, config,
            _references(FIELD), NO_WEIGHTS,
        )
        request_sq.append(np.sum(_error(run.q, attitude) ** 2))
        quest_sq.append(np.sum(_error(single, attitude) ** 2))
    ratio = np.mean(request_sq) / np.mean(quest_sq)
    # Each mean of 200 three-axis squared errors has a relative spread of
    # about sqrt(2/600) = 6 %, so the ratio is within about 25 % at 3 sigma.
    assert 0.75 < ratio * ticks < 1.25


@pytest.mark.parametrize("rho", [1.0, 0.98])
def test_nees_with_noisy_gyro(rho: float) -> None:
    # A single noisy magnetometer whose inertial field turns, on a rotating
    # body with noisy gyros. Once resolved, the normalized estimation error
    # squared has three degrees of freedom; its sum over 300 independent runs
    # at each of three fixed ticks must fall in the chi-square 99.9 %
    # interval (Wilson-Hilferty approximation of the quantiles).
    runs, ticks = 300, 121
    gyro_std, angle_std = 2e-4, 2e-3
    mag_std = angle_std * FIELD_NORM
    config = _config(gyro_std, mag_std, css=False)
    rate = np.array([0.02, -0.01, 0.015])
    axis = np.array([0.3, 0.9, -0.2]) / np.linalg.norm([0.3, 0.9, -0.2])
    checks = (40, 80, 120)
    nees = {k: 0.0 for k in checks}
    rng = np.random.default_rng(99 if rho == 1.0 else 7)
    for _ in range(runs):
        initial = _rodrigues(rng.standard_normal(3) * 1.5)
        run = Run(rho)
        for tick in range(ticks):
            attitude = _rodrigues(-rate * tick) @ initial
            field = _rodrigues(4e-3 * tick * axis) @ FIELD
            readings = _readings(rng, attitude, rate, field, gyro_std, mag_std, False)
            run.step(0.0 if tick == 0 else 1.0, readings, config, field)
            if tick in checks:
                assert run.resolved
                error = _error(run.q, attitude)
                nees[tick] += float(error @ np.linalg.solve(run.p[:3, :3], error))
    dof = 3 * runs
    spread = 3.29 * np.sqrt(2.0 / (9.0 * dof))
    low = dof * (1.0 - 2.0 / (9.0 * dof) - spread) ** 3
    high = dof * (1.0 - 2.0 / (9.0 * dof) + spread) ** 3
    for tick in checks:
        assert low < nees[tick] < high, (tick, nees[tick] / dof)


def test_memory_starts_empty_when_the_row_is_loaded() -> None:
    table = EstimatorTable()
    i_request = table.register(AttitudeREQUEST(0.9))
    i_quest = table.register(AttitudeQUEST())
    runtime = table.to_runtime()
    assert runtime.ukf_params[i_request].tolist() == [0.9, 0.0, 0.0, 0.0, 0.0]
    live = table.allocate_live()
    assert live.mem.shape == (REQUEST_MEMORY_SIZE,)
    work = new_estimator_work()
    assert switch_estimator(i_request, 0, True, work, runtime, live) == EST_REQUEST
    live.mem[:] = 1.0
    # Same row, same mode: the memory stays.
    switch_estimator(i_request, 0, False, work, runtime, live)
    assert np.all(live.mem == 1.0)
    # Leaving and coming back, or a reset: empty again.
    switch_estimator(i_quest, 1, False, work, runtime, live)
    switch_estimator(i_request, 2, False, work, runtime, live)
    assert not np.any(live.mem)
    live.mem[:] = 1.0
    switch_estimator(i_request, 3, True, work, runtime, live)
    assert not np.any(live.mem)


# ---------------------------------------------------------------------------
# Reviewer regressions: observability from the inertial references, and the
# process noise of the rate that was actually used. Stationary body, exact
# magnetometer along an inertial axis, 1 nT noise on 30 uT, gyro noise 1e-3.
# ---------------------------------------------------------------------------
B_FIELD = 30e-6  # T
B_STD = 1e-9  # T
G_STD = 1e-3  # rad/s
NAN3 = np.full(3, np.nan)
X_AXIS = np.array([B_FIELD, 0.0, 0.0])
Y_AXIS = np.array([0.0, B_FIELD, 0.0])
SIGMA_DIRECTION = B_STD / B_FIELD  # rad, the angular sigma of one direction


def _fixed_run(gyros: list, fields: list, rho: float = 1.0) -> list:
    """REQUEST on a stationary body: per tick a gyro reading and a field (or None).

    ``fields`` is the inertial field, equal to the body field because the body
    does not turn. Returns the run after every tick as ``(resolved, q, P)``.
    """
    config = _config(G_STD, B_STD, css=False)
    run = Run(rho)
    out = []
    for tick, (gyro, field) in enumerate(zip(gyros, fields)):
        mag = NAN3 if field is None else field
        readings = np.concatenate([gyro, mag])
        run.step(0.0 if tick == 0 else 1.0, readings, config, X_AXIS if field is None else field)
        out.append((run.resolved, run.q.copy(), run.p[:3, :3].copy()))
    return out


@pytest.mark.parametrize("first_z", [0.0, 1e-3])
def test_a_fixed_reference_stays_unresolved_whatever_the_gyro_says(first_z: float) -> None:
    # The same inertial and body field at 0 s and 1 s. The body vectors are
    # turned apart by the gyro error (first_z over 1 s) and look independent;
    # the inertial references span one direction, so the rotation about the
    # field is unobservable and no solution may be reported. Before the fix
    # first_z = 1e-3 gave the covariance diagonal [1.0022, 1.1e-9, 2.5e-7].
    gyros = [np.array([0.0, 0.0, first_z]), np.zeros(3), np.zeros(3)]
    ticks = _fixed_run(gyros, [X_AXIS, X_AXIS, X_AXIS])
    for resolved, q, p in ticks:
        assert not resolved
        assert np.all(np.isnan(p))
        np.testing.assert_array_equal(q, IDENTITY)


def test_inertial_information_is_the_sum_over_the_references() -> None:
    # G = sum (I - r r^T) / sigma^2 over the references, never turned: for two
    # copies of one direction it has rank two however the gyro turned the bodies.
    config = _config(G_STD, B_STD, css=False)
    run = Run()
    run.step(0.0, np.concatenate([[0.0, 0.0, 1e-3], X_AXIS]), config, X_AXIS)
    run.step(1.0, np.concatenate([np.zeros(3), X_AXIS]), config, X_AXIS)
    expected = 2.0 * np.diag([0.0, 1.0, 1.0]) / SIGMA_DIRECTION**2
    np.testing.assert_allclose(run.memory[29:38].reshape(3, 3), expected, rtol=1e-12)
    # The body information F did gain a rank from the gyro: that is the trap.
    assert np.linalg.eigvalsh(run.memory[11:20].reshape(3, 3))[0] > 0.0


def _perpendicular_references(gyro_on_arrival: np.ndarray, middle: np.ndarray) -> list:
    """x then y references (body = inertial), then a tick without a direction."""
    gyros = [np.zeros(3), middle, gyro_on_arrival]
    return _fixed_run(gyros, [X_AXIS, Y_AXIS, None])


def _expected_after_two_perpendicular_references() -> np.ndarray:
    # F = U-without-gyro = (I - xx^T + I - yy^T) / sigma^2 = diag(1, 1, 2) / sigma^2; the
    # rate noise of the first interval (gyro 1e-3, dt 1, no rotation) adds
    # F N F, so P = F^-1 (F + F N F) F^-1 with F_0 = (I - xx^T) / sigma^2 in the
    # noise term (the information of the first tick only).
    f0 = np.diag([0.0, 1.0, 1.0]) / SIGMA_DIRECTION**2
    f1 = np.diag([1.0, 1.0, 2.0]) / SIGMA_DIRECTION**2
    noise = G_STD**2 * np.eye(3)
    inverse = np.linalg.inv(f1)
    return inverse @ (f1 + f0 @ noise @ f0) @ inverse


@pytest.mark.parametrize("arrival", ["valid zero gyro", "missing gyro"])
def test_propagation_noise_is_that_of_the_rate_used(arrival: str) -> None:
    # Resolve from x and y references, then propagate one more second with no
    # new direction. The interval used the previous tick's valid zero rate, so
    # it adds that rate's noise, G_STD^2 dt^2 = 1e-6 rad^2 per axis, however
    # the sample at its end looks: a missing gyro on arrival used to add zero.
    arriving = np.zeros(3) if arrival == "valid zero gyro" else NAN3
    ticks = _perpendicular_references(arriving, np.zeros(3))
    assert not ticks[0][0]
    assert ticks[1][0] and ticks[2][0]
    np.testing.assert_allclose(ticks[1][2], _expected_after_two_perpendicular_references(), rtol=1e-9)
    added = ticks[2][2] - ticks[1][2]
    np.testing.assert_allclose(added, G_STD**2 * np.eye(3), rtol=1e-6)
    # The attitude is unchanged by a tick without a direction (stationary).
    assert np.linalg.norm(_log(_rotation(ticks[2][1]) @ _rotation(ticks[1][1]).T)) < 1e-12


@pytest.mark.parametrize("rho", [1.0, 0.4])
def test_held_gyro_correlation_survives_a_direction_update(rho: float) -> None:
    # The same gyro error moves the first observation for two seconds and
    # the second for one. In the attitude solution the first direction's
    # share is F1^-1 rho F0 = diag(0, 1, rho/(1+rho)). Each axis gains
    # (1 + share)^2 - share^2 times the gyro variance in the last second.
    ticks = _fixed_run([np.zeros(3), NAN3, NAN3], [X_AXIS, Y_AXIS, None], rho)
    added = ticks[2][2] - ticks[1][2]
    expected = G_STD**2 * np.diag([1.0, 3.0, 1.0 + 2.0 * rho / (1.0 + rho)])
    np.testing.assert_allclose(added, expected, rtol=1e-9)


@pytest.mark.parametrize("intervals", [2, 10])
def test_held_gyro_variance_tracks_elapsed_time(intervals: int) -> None:
    # Reusing one sample for T seconds gives Var(T e) = T^2 Var(e),
    # independent of the number of intervening ticks. Independent samples
    # give Var(sum e_i) = T Var(e) for T steps of one second.
    config = _config(G_STD, B_STD, css=False)
    zero = np.zeros(3)
    for steps, arrival, factor in (
        (1, NAN3, intervals**2),
        (intervals, NAN3, intervals**2),
        (intervals, zero, intervals),
    ):
        run = Run()
        run.step(0.0, np.concatenate([zero, X_AXIS]), config, X_AXIS)
        run.step(1.0, np.concatenate([zero, Y_AXIS]), config, Y_AXIS)
        before = run.p[:3, :3].copy()
        for _ in range(steps):
            run.step(intervals / steps, np.concatenate([arrival, NAN3]), config, Y_AXIS)
        expected = factor * G_STD**2 * np.eye(3)
        np.testing.assert_allclose(run.p[:3, :3] - before, expected, rtol=1e-9)


def test_held_gyro_cross_covariance_turns_with_the_body() -> None:
    # A single anisotropic sample drives two unequal turns. Sum the two
    # sensitivities to its error before taking the covariance.
    config = _config(G_STD, B_STD, css=False)
    std = G_STD * np.array([1.0, 2.0, 3.0])
    config[4][0, :3, :3] = np.diag(std)
    noise = np.diag(std**2)
    run = Run()
    rate = np.array([0.1, -0.2, 0.3])
    run.step(0.0, np.concatenate([np.zeros(3), X_AXIS]), config, X_AXIS)
    run.step(1.0, np.concatenate([rate, Y_AXIS]), config, Y_AXIS)
    before = run.p[:3, :3].copy()
    run.step(0.4, np.concatenate([NAN3, NAN3]), config, X_AXIS)
    run.step(0.7, np.concatenate([np.zeros(3), NAN3]), config, X_AXIS)
    turn = _rodrigues(-1.1 * rate)
    sensitivity = 0.4 * turn + 0.7 * _rodrigues(-0.7 * rate)
    expected = turn @ before @ turn.T + sensitivity @ noise @ sensitivity.T
    np.testing.assert_allclose(run.p[:3, :3], expected, atol=1e-15, rtol=1e-10)
    # An independent reading arrived at the end of the second interval.
    run.step(0.3, np.concatenate([NAN3, NAN3]), config, X_AXIS)
    np.testing.assert_allclose(run.p[:3, :3], expected + 0.3**2 * noise, atol=1e-15, rtol=1e-10)


def test_large_weight_cannot_resolve_parallel_references() -> None:
    # A non-axis-aligned unit vector gives a nonzero determinant to roundoff.
    # Scaling its projector, even repeatedly, cannot constrain roll about it.
    config = _config(G_STD, 1e-12, css=False)
    run = Run()
    field = np.array([2e-5, 1e-5, 2e-5])
    weights = np.array([1.0, 1e6])
    for i, ref in enumerate((field, field, -field, Y_AXIS)):
        readings = np.concatenate([np.zeros(3), ref])
        run.q, run.w, _ = step_request(
            run.q, run.w, run.p, run.memory, run.rho, float(i > 0),
            readings, config, _references(ref), weights,
        )
        if i < 3:
            assert np.all(np.isnan(run.p[:3, :3]))
        else:
            # A genuine change in field direction resolves the same history.
            assert run.resolved
            np.testing.assert_allclose(_rotation(run.q), np.eye(3), atol=1e-10)


def test_without_any_gyro_the_propagation_adds_no_noise() -> None:
    # No gyro reading has ever arrived: no rate, so no rate noise either.
    ticks = _fixed_run([NAN3, NAN3, NAN3], [X_AXIS, Y_AXIS, None])
    expected = np.linalg.inv(np.diag([1.0, 1.0, 2.0]) / SIGMA_DIRECTION**2)
    np.testing.assert_allclose(ticks[1][2], expected, rtol=1e-9)
    np.testing.assert_allclose(ticks[2][2], expected, rtol=1e-9)


def test_a_turning_field_resolves_with_a_consistent_covariance_despite_gyro_noise() -> None:
    # Positive control: a stationary body and a field turning 4e-3 rad per
    # tick, magnetometer 1 nT on 30 uT and a noisy gyro (true rate zero). The
    # inertial references span two directions, so the attitude resolves, and
    # the mean normalized estimation error squared over many runs is about 3.
    runs, ticks = 150, 41
    config = _config(G_STD, B_STD, css=False)
    axis = np.array([0.3, 0.9, -0.2]) / np.linalg.norm([0.3, 0.9, -0.2])
    rng = np.random.default_rng(11)
    nees = []
    for _ in range(runs):
        initial = _rodrigues(rng.standard_normal(3) * 1.5)
        run = Run()
        for tick in range(ticks):
            field = _rodrigues(4e-3 * tick * axis) @ X_AXIS
            readings = np.concatenate(
                [G_STD * rng.standard_normal(3), initial @ field + B_STD * rng.standard_normal(3)]
            )
            run.step(0.0 if tick == 0 else 1.0, readings, config, field)
        assert run.resolved
        error = _error(run.q, initial)
        nees.append(float(error @ np.linalg.solve(run.p[:3, :3], error)))
    # A mean of 150 chi-square(3) values has a standard deviation of 0.2.
    assert 2.4 < np.mean(nees) < 3.6, np.mean(nees)
