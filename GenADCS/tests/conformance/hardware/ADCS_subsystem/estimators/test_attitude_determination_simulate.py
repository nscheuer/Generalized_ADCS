"""Conformance: QUEST and TRIAD inside simulate() on every backend.

The satellites are built from the public Python API and handed to
``simulate(backend=...)``. Every expected value is computed here with numpy
from the recorded sensor readings and the true attitude, never from another
backend or from GenADCS estimator code:

- the body Sun direction of a cube of coarse Sun sensors on the body axes is
  ``[y(+x) - y(-x), y(+y) - y(-y), y(+z) - y(-z)]``, normalized;
- the attitude covariance is the first-order covariance of a hand-written
  SVD Wahba solver (QUEST) or TRIAD solver, obtained by central differences
  with each body direction moved in its tangent plane by its noise sigma, as
  in M. D. Shuster and S. D. Oh, "Three-Axis Attitude Determination from
  Vector Observations," Journal of Guidance and Control 4(1), 1981, pp. 70-77,
  doi:10.2514/3.19717;
- a direction's sigma comes from its sensor's noise: ``std / |B|`` for an
  isotropic magnetometer, and the 1e-6 rad floor for a noise-free one.
"""

import math
from importlib import import_module
from typing import Any

import numpy as np
import pytest

from GenADCS import (
    DE421,
    GNSS,
    IGRF14,
    ADCSSubsystem,
    AttitudeState,
    CoupledRK4Propagator,
    CoupledSolver,
    DynamicsConfig,
    Earth,
    Environment,
    OnboardInputs,
    OrbitalState,
    ResultsFormat,
    Satellite,
    SatelliteGeometry,
    State,
    simulate,
)
from GenADCS.backends.python.hardware.ADCS_subsystem import (
    AttitudeEKF,
    AttitudeMEKF,
    AttitudeQUEST,
    AttitudeREQUEST,
    AttitudeTRIAD,
    OrbitGNSS,
)
from GenADCS.backends.python.hardware.ADCS_subsystem.sensors import (
    CoarseSunSensor,
    FineSunSensor,
    Gyroscope,
    Magnetometer,
)
from GenADCS.backends.python.hardware.ADCS_subsystem.state_machine import (
    ADCSMode,
    ADCSStateMachine,
)
from GenADCS.backends.python.hardware.OBC_subsystem import OBCSubsystem
from GenADCS.backends.python.hardware.OBC_subsystem.state_machine import (
    CovarianceBelow,
    Mode,
    StateMachine,
    Transition,
)

IDENTITY = np.array([1.0, 0.0, 0.0, 0.0])
BACKENDS = ("Python", "C", "Rust")
BACKEND_MODULES = {"Python": "python", "C": "cpp", "Rust": "rust"}
KNOWN_ORBIT = OnboardInputs(orbit="ideal")
JD0 = 2_461_000.5
Q0 = np.array([0.8, 0.3, -0.4, 0.33]) / np.linalg.norm([0.8, 0.3, -0.4, 0.33])
TUMBLE = (0.01, -0.02, 0.015)  # rad/s; the body turns about 90 deg in 60 s
MAG_STD = 1e-7  # T, isotropic: about 3e-3 rad of direction noise
SIGMA_FLOOR = 1e-6  # rad: the sigma of a noise-free direction
CUBE = ([1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1])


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


def _angle(q: np.ndarray, q_true: np.ndarray) -> float:
    """Rotation angle between two attitudes (NaN when ``q`` is not finite)."""
    q = np.asarray(q, dtype=float)
    if not np.all(np.isfinite(q)):
        return math.nan
    return 2.0 * math.acos(min(1.0, abs(float(np.dot(q, q_true)))))


def _rot(q: np.ndarray) -> np.ndarray:
    """Matrix taking inertial components to body components for attitude ``q``.

    Scalar-first Hamilton quaternion; ``b = _rot(q) @ B``.
    """
    q = np.asarray(q, dtype=float) / np.linalg.norm(q)
    s, v = q[0], q[1:]
    k = np.array([[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]])
    return (s * s - v @ v) * np.eye(3) + 2.0 * np.outer(v, v) + 2.0 * s * k


def _cube_sun(row: np.ndarray) -> np.ndarray:
    # A face turned away from the Sun reads 0 (Python, Rust) or NaN (C++).
    row = np.nan_to_num(np.asarray(row, dtype=float), nan=0.0)
    s = np.array([row[0] - row[1], row[2] - row[3], row[4] - row[5]])
    return s / np.linalg.norm(s)


def _frame(u: np.ndarray, v: np.ndarray) -> np.ndarray:
    t2 = np.cross(u, v)
    t2 /= np.linalg.norm(t2)
    return np.column_stack((u, t2, np.cross(u, t2)))


def _triad_by_hand(bodies: np.ndarray, references: np.ndarray) -> np.ndarray:
    """Reference-to-body DCM from two pairs, the first trusted (Black 1964)."""
    return _frame(bodies[0], bodies[1]) @ _frame(references[0], references[1]).T


def _wahba_by_hand(bodies: np.ndarray, references: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Reference-to-body DCM minimizing Wahba's loss, by SVD."""
    u, _, vt = np.linalg.svd((weights[:, None] * bodies).T @ references)
    return u @ np.diag([1.0, 1.0, np.linalg.det(u) * np.linalg.det(vt)]) @ vt


def _linearized_covariance(solve, bodies: np.ndarray, sigmas: np.ndarray) -> np.ndarray:
    """First-order body-frame attitude covariance of ``solve`` by central differences.

    The references equal the bodies (the covariance depends only on the body
    geometry), so the unperturbed solution is the identity.
    """
    references = bodies.copy()
    truth = solve(bodies, references)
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
                e = solve(moved, references) @ truth.T
                delta.append(0.5 * np.array([e[2, 1] - e[1, 2], e[0, 2] - e[2, 0], e[1, 0] - e[0, 1]]))
            columns.append(sigma * (delta[0] - delta[1]) / (2.0 * step))
    jacobian = np.column_stack(columns)
    return jacobian @ jacobian.T


# ----------------------------------------------------------------- scenario
def _magnetometer(std: float = MAG_STD) -> Magnetometer:
    return Magnetometer(np.zeros(3), IDENTITY, IDENTITY, 1.0, np.eye(3) * std**2, np.zeros(3))


def _gyroscope() -> Gyroscope:
    return Gyroscope(np.zeros(3), IDENTITY, IDENTITY, 1.0, np.eye(3) * 1e-8, np.zeros(3))


def _css(normal, variance: float = 1e-30) -> CoarseSunSensor:
    return CoarseSunSensor(
        np.zeros(3), IDENTITY, IDENTITY, np.asarray(normal, float), 1.0, 10.0, variance, 0.0, np.pi / 2
    )


def _cube(variance: float = 1e-30) -> list:
    return [_css(n, variance) for n in CUBE]


def _state(q: np.ndarray, rate=TUMBLE, sunlit: bool = True) -> State:
    radius = 6_878_137.0
    speed = math.sqrt(3.986004418e14 / radius)
    pos = (1.0 if sunlit else -1.0) * radius * _sun_direction(JD0)
    axis = np.array([0.0, 0.0, 1.0])
    vel = speed * np.cross(axis, pos) / np.linalg.norm(np.cross(axis, pos))
    return State(AttitudeState(q, tuple(rate)), OrbitalState.from_cartesian(tuple(pos), tuple(vel), JD0))


def _run(
    satellite: Satellite,
    state: State,
    tf: float,
    backend: str,
    *,
    inputs: OnboardInputs = KNOWN_ORBIT,
    **fmt: Any,
) -> dict[str, np.ndarray]:
    fields = dict(
        satellite_attitude=True,
        estimated_attitude=True,
        estimated_covariance=True,
        magnetometer_reading=True,
        coarse_sun_sensor_reading=True,
    )
    fields.update(fmt)
    result = simulate(
        satellite,
        Environment(planetary_body=Earth(), magnetic_field=IGRF14(), ephemeris=DE421()),
        DynamicsConfig(forces=[], torques=[]),
        state,
        CoupledSolver(CoupledRK4Propagator(1.0), tf=tf),
        onboard_inputs=inputs,
        backend=backend,
        seed=3,
        resultsformat=ResultsFormat(N=1, **fields),
    )
    return result.satellites["sat_000"].fields


def _geometry() -> SatelliteGeometry:
    return SatelliteGeometry(4.0, np.diag([0.035, 0.035, 0.008]), [])


def _covariances(fields: dict) -> np.ndarray:
    return np.asarray(fields["estimated_covariance"]).reshape(-1, 6, 6)


# ----------------------------------------------------------------- tests
@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("kind", (AttitudeQUEST, AttitudeTRIAD, AttitudeREQUEST))
@pytest.mark.parametrize("navigation", (False, True))
def test_gnss_is_not_an_attitude_sensor(backend: str, kind: Any, navigation: bool) -> None:
    # The receiver has no mounting rotation. Its presence must not prevent a
    # gyro rate from being available before the first attitude solution.
    adcs = ADCSSubsystem(
        sensors=[GNSS(np.eye(6), np.zeros(6)), _gyroscope()],
        estimator=kind(),
        orbit_estimator=OrbitGNSS() if navigation else None,
    )
    fields = _run(
        Satellite(_geometry(), adcs),
        _state(Q0),
        1.0,
        backend,
        gnss_reading=True,
        gyroscope_reading=True,
        estimated_rate=True,
        estimated_position=navigation,
        estimated_velocity=navigation,
    )
    assert np.isnan(_covariances(fields)[:, :3, :3]).all()
    assert np.isfinite(fields["gyroscope_reading"]).all()
    np.testing.assert_array_equal(fields["estimated_rate"], fields["gyroscope_reading"])
    gnss = fields["gnss_reading"]
    assert np.isfinite(gnss).all()
    if navigation:
        np.testing.assert_array_equal(fields["estimated_position"], gnss[:, :3])
        np.testing.assert_array_equal(fields["estimated_velocity"], gnss[:, 3:])


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("kind", (AttitudeQUEST, AttitudeTRIAD))
def test_coarse_sun_cube_resolves_attitude_exactly(backend: str, kind: Any) -> None:
    # Noise-free magnetometer and coarse Sun cube, tumbling: every lit face
    # (including ones at grazing incidence) enters the Sun direction, so the
    # determination is exact at every tick.
    satellite = Satellite(
        _geometry(),
        ADCSSubsystem(sensors=[_magnetometer(1e-15), *_cube(), _gyroscope()], estimator=kind()),
    )
    fields = _run(satellite, _state(Q0), 60.0, backend)
    errors = [_angle(q, t) for q, t in zip(fields["estimated_attitude"], fields["satellite_attitude"])]
    assert max(errors) < 1e-6


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("kind", (AttitudeQUEST, AttitudeTRIAD))
def test_recorded_covariance_is_the_body_frame_shuster_oh_covariance(backend: str, kind: Any) -> None:
    # Magnetometer with 1e-7 T noise and a noise-free coarse Sun cube. QUEST
    # weights each direction by 1/sigma^2; TRIAD takes the (more precise) Sun
    # direction as its primary. The body turns about 90 deg in 60 s, so a
    # covariance built from the inertial directions would not rotate with it.
    satellite = Satellite(
        _geometry(),
        ADCSSubsystem(sensors=[_magnetometer(), *_cube(), _gyroscope()], estimator=kind()),
    )
    fields = _run(satellite, _state(Q0), 60.0, backend)
    covariances = _covariances(fields)[:, :3, :3]
    for k, (mag, css) in enumerate(zip(fields["magnetometer_reading"], fields["coarse_sun_sensor_reading"])):
        sun = _cube_sun(css)
        field = np.asarray(mag) / np.linalg.norm(mag)
        sigmas = np.array([SIGMA_FLOOR, MAG_STD / np.linalg.norm(mag)])
        bodies = np.array([sun, field])
        if kind is AttitudeQUEST:
            expected = _linearized_covariance(
                lambda b, r: _wahba_by_hand(b, r, 1.0 / sigmas**2), bodies, sigmas
            )
        else:
            expected = _linearized_covariance(_triad_by_hand, bodies, sigmas)
        np.testing.assert_allclose(covariances[k], expected, rtol=1e-4, atol=1e-6 * np.max(np.diag(expected)))
    # The covariance turns with the body (the field direction drifts a little
    # along the orbit), not with the inertial frame.
    rotations = [_rot(q) for q in fields["satellite_attitude"]]
    first, last = covariances[1], covariances[-1]
    turn = rotations[-1] @ rotations[1].T
    assert math.degrees(math.acos((np.trace(turn) - 1.0) / 2.0)) > 60.0
    scale = np.linalg.norm(first)
    assert np.linalg.norm(last - turn @ first @ turn.T) < 0.2 * scale
    assert np.linalg.norm(last - first) > 0.5 * scale


@pytest.mark.parametrize("backend", BACKENDS)
def test_triad_trusts_the_most_precise_direction(backend: str) -> None:
    # The magnetometer is listed first but is noisier than the coarse Sun
    # cube, so TRIAD must reproduce the Sun direction exactly.
    satellite = Satellite(
        _geometry(),
        ADCSSubsystem(sensors=[_magnetometer(), *_cube(), _gyroscope()], estimator=AttitudeTRIAD()),
    )
    fields = _run(satellite, _state(Q0), 20.0, backend)
    for q_est, q_true, css in zip(
        fields["estimated_attitude"], fields["satellite_attitude"], fields["coarse_sun_sensor_reading"]
    ):
        sun_body = _cube_sun(css)
        sun_inertial = _rot(q_true).T @ sun_body
        assert np.linalg.norm(_rot(q_est) @ sun_inertial - sun_body) < 1e-8


@pytest.mark.parametrize("backend", BACKENDS)
def test_quest_weights_are_keyed_per_sensor(backend: str) -> None:
    # A disabled fine Sun sensor leads the list. Its weight must not slide
    # onto the magnetometer: the magnetometer's weight 4 halves its sigma.
    fine_sun = FineSunSensor(
        np.zeros(3), IDENTITY, IDENTITY, np.eye(2) * 1e-8, np.zeros(2), np.array([1.0, 1.0])
    )
    fine_sun.enabled = False
    sensors = [fine_sun, _magnetometer(), *_cube(), _gyroscope()]
    weights = np.array([100.0, 4.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0])
    satellite = Satellite(
        _geometry(), ADCSSubsystem(sensors=sensors, estimator=AttitudeQUEST(weights=weights))
    )
    fields = _run(satellite, _state(Q0), 10.0, backend)
    covariances = _covariances(fields)[:, :3, :3]
    for k, (mag, css) in enumerate(zip(fields["magnetometer_reading"], fields["coarse_sun_sensor_reading"])):
        bodies = np.array([_cube_sun(css), np.asarray(mag) / np.linalg.norm(mag)])
        sigmas = np.array([SIGMA_FLOOR, 0.5 * MAG_STD / np.linalg.norm(mag)])
        expected = _linearized_covariance(lambda b, r: _wahba_by_hand(b, r, 1.0 / sigmas**2), bodies, sigmas)
        np.testing.assert_allclose(covariances[k], expected, rtol=1e-4, atol=1e-6 * np.max(np.diag(expected)))


@pytest.mark.parametrize("backend", BACKENDS)
def test_quest_weights_need_one_weight_per_sensor(backend: str) -> None:
    satellite = Satellite(
        _geometry(),
        ADCSSubsystem(
            sensors=[_magnetometer(), *_cube(), _gyroscope()],
            estimator=AttitudeQUEST(weights=np.array([1.0, 2.0])),
        ),
    )
    with pytest.raises(ValueError, match="one weight per ADCS sensor"):
        _run(satellite, _state(Q0), 2.0, backend)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("kind", (AttitudeQUEST, AttitudeTRIAD))
def test_no_solution_records_nan_covariance(backend: str, kind: Any) -> None:
    # In eclipse only the magnetometer gives a direction: the attitude is held
    # and the covariance is NaN, so CovarianceBelow cannot fire on an empty P.
    adcs_sm = ADCSStateMachine(
        initial="safe",
        modes=[
            ADCSMode(name="safe", estimator=kind()),
            ADCSMode(name="nominal", estimator=AttitudeMEKF(IDENTITY, np.zeros(3), np.eye(6) * 1e-2, 1e-8)),
        ],
    )
    obc = OBCSubsystem(
        state_machine=StateMachine(
            initial="acquire",
            modes=[Mode("acquire", bindings={"adcs": "safe"}), Mode("track", bindings={"adcs": "nominal"})],
            transitions=[Transition("acquire", "track", CovarianceBelow(1e-6))],
        )
    )
    satellite = Satellite(
        _geometry(),
        ADCSSubsystem(sensors=[_magnetometer(), *_cube(), _gyroscope()], state_machine=adcs_sm),
        obc=obc,
    )
    with pytest.raises(ValueError, match="covariance"):
        _run(satellite, _state(Q0, (0.0, 0.0, 0.0), sunlit=False), 10.0, backend)
    fields = _run(
        satellite,
        _state(Q0, (0.0, 0.0, 0.0), sunlit=False),
        10.0,
        backend,
        inputs=OnboardInputs(orbit="ideal", on_missing="inhibit"),
        adcs_mode=True,
    )
    assert np.all(fields["adcs_mode"][:, 0] == 0.0)
    assert np.all(np.isnan(_covariances(fields)[:, :3, :3]))
    np.testing.assert_array_equal(fields["estimated_attitude"], np.tile(IDENTITY, (fields["estimated_attitude"].shape[0], 1)))


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("separation", (1e-7, 1e-4))
def test_resolve_rejects_nearly_parallel_directions(backend: str, separation: float) -> None:
    api = import_module(f"GenADCS.backends.{BACKEND_MODULES[backend]}.hardware.ADCS_subsystem")
    rotation = _rot(Q0)
    references = np.array([[1.0, 0.0, 0.0], [1.0, separation, 0.0]])
    bodies = references @ rotation.T
    with pytest.raises(ValueError):
        api.AttitudeQUEST().resolve(bodies, references)
    with pytest.raises(ValueError):
        api.AttitudeTRIAD().resolve(bodies[0], bodies[1], references[0], references[1])


@pytest.mark.parametrize("backend", BACKENDS)
def test_resolve_is_exact_just_above_the_parallel_threshold(backend: str) -> None:
    api = import_module(f"GenADCS.backends.{BACKEND_MODULES[backend]}.hardware.ADCS_subsystem")
    rotation = _rot(Q0)
    references = np.array([[1.0, 0.0, 0.0], [1.0, 2e-3, 0.0]])
    bodies = references @ rotation.T
    # Within the resolution of the angle metric (acos near 1).
    q = np.asarray(api.AttitudeQUEST().resolve(bodies, references))
    assert _angle(q, Q0) < 1e-7
    q = np.asarray(api.AttitudeTRIAD().resolve(bodies[0], bodies[1], references[0], references[1]))
    assert _angle(q, Q0) < 1e-7


@pytest.mark.parametrize("backend", BACKENDS)
def test_mode_without_estimator_records_nan(backend: str) -> None:
    # No subsystem estimator: QUEST in "safe", nothing in "idle".
    adcs_sm = ADCSStateMachine(
        initial="safe",
        modes=[ADCSMode(name="safe", estimator=AttitudeQUEST()), ADCSMode(name="idle")],
        timeline=[(5.0, "idle")],
    )
    satellite = Satellite(
        _geometry(), ADCSSubsystem(sensors=[_magnetometer(1e-15), *_cube(), _gyroscope()], state_machine=adcs_sm)
    )
    fields = _run(satellite, _state(Q0), 10.0, backend, adcs_mode=True)
    modes = fields["adcs_mode"][:, 0]
    safe, idle = modes == 0.0, modes == 1.0
    assert safe.sum() >= 4 and idle.sum() >= 4
    errors = [_angle(q, t) for q, t in zip(fields["estimated_attitude"][safe], fields["satellite_attitude"][safe])]
    assert max(errors) < 1e-6
    assert np.all(np.isnan(fields["estimated_attitude"][idle]))
    assert np.all(np.isnan(fields["estimated_covariance"][idle]))


@pytest.mark.parametrize("backend", BACKENDS)
def test_idle_ticks_do_not_accumulate_prediction_time(backend: str) -> None:
    # With no measurements and a constant 0.1 rad/s about +Z, each active
    # one-second tick rotates the inertial-to-body attitude by -0.1 rad.
    filt = AttitudeMEKF(
        IDENTITY, np.array([0.0, 0.0, 0.1]), np.eye(6) * 1e-2, 0.0, propagation="constant_rate"
    )
    machine = ADCSStateMachine(
        initial="active",
        modes=[ADCSMode(name="active", estimator=filt), ADCSMode(name="idle")],
        timeline=[(2.0, "idle"), (5.0, "active")],
    )
    satellite = Satellite(_geometry(), ADCSSubsystem(state_machine=machine))
    result = simulate(
        satellite, Environment(), DynamicsConfig(forces=[], torques=[]), _state(IDENTITY),
        CoupledSolver(CoupledRK4Propagator(1.0), tf=6.0, progress=False),
        backend=backend, resultsformat=ResultsFormat(estimated_attitude=True, adcs_mode=True),
    )
    fields = result.satellites["sat_000"].fields
    np.testing.assert_array_equal(fields["adcs_mode"][:, 0], [0, 0, 1, 1, 1, 0, 0])
    attitude = fields["estimated_attitude"]
    assert np.isnan(attitude[2:5]).all()
    for row, ticks in ((0, 0), (1, 1), (5, 2), (6, 3)):
        expected = [math.cos(0.05 * ticks), 0.0, 0.0, -math.sin(0.05 * ticks)]
        np.testing.assert_allclose(attitude[row], expected, rtol=0.0, atol=1e-12)


@pytest.mark.parametrize("backend", BACKENDS)
def test_estimator_resumes_after_a_mode_without_one(backend: str) -> None:
    # MEKF -> no estimator -> MEKF: the idle rows are NaN and the MEKF
    # resumes from the attitude held through the idle mode.
    adcs_sm = ADCSStateMachine(
        initial="safe",
        modes=[
            ADCSMode(name="safe", estimator=AttitudeMEKF(Q0, np.zeros(3), np.eye(6) * 1e-2, 1e-8)),
            ADCSMode(name="idle"),
        ],
        timeline=[(4.0, "idle"), (7.0, "safe")],
    )
    satellite = Satellite(
        _geometry(), ADCSSubsystem(sensors=[_magnetometer(), *_cube(1e-6), _gyroscope()], state_machine=adcs_sm)
    )
    fields = _run(satellite, _state(Q0), 10.0, backend, adcs_mode=True)
    modes = fields["adcs_mode"][:, 0]
    idle = modes == 1.0
    resumed = (modes == 0.0) & (np.arange(modes.size) > np.flatnonzero(idle).max())
    assert idle.sum() >= 2 and resumed.sum() >= 2
    assert np.all(np.isnan(fields["estimated_attitude"][idle]))
    errors = [_angle(q, t) for q, t in zip(fields["estimated_attitude"][resumed], fields["satellite_attitude"][resumed])]
    # The first resumed tick still carries the attitude held through the idle
    # mode (the satellite tumbles about 6 degrees in 3 s), and the censored
    # coarse Sun readings (#305) only pull it partly back on the first update.
    # The filter is back within half a degree by the next tick.
    assert errors[0] < math.radians(2.5)
    assert max(errors[1:]) < math.radians(0.5)


@pytest.mark.parametrize("backend", BACKENDS)
def test_mode_can_start_an_ekf_after_idle(backend: str) -> None:
    adcs_sm = ADCSStateMachine(
        initial="a",
        modes=[
            ADCSMode(name="a"),
            ADCSMode(name="b", estimator=AttitudeEKF(IDENTITY, np.zeros(3), np.eye(7) * 1e-3, 1e-8)),
        ],
        timeline=[(2.0, "b")],
    )
    satellite = Satellite(
        _geometry(), ADCSSubsystem(sensors=[_magnetometer(), *_cube(), _gyroscope()], state_machine=adcs_sm)
    )
    fields = _run(satellite, _state(Q0), 4.0, backend, adcs_mode=True)
    np.testing.assert_array_equal(fields["adcs_mode"][:, 0], [0, 0, 1, 1, 1])
    covariance = fields["estimated_covariance"]
    assert covariance.shape == (5, 49)
    assert np.isnan(covariance[:2]).all()
    assert np.isfinite(covariance[2:]).all()
