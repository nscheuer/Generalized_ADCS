"""``expected_reading_missing`` through ``simulate()`` on every backend.

Each case is built so that the answer follows from the geometry alone: the
estimate either puts the target well inside the field of view or it does not,
and the true target either is in view or is not. The margin and sweep cases
are checked against a numpy rule written in this file, which uses a finite
difference of the plain ``atan2`` angle model for the predicted spread.

Conventions: scalar-first ``q_body<-inertial``, left error
``q_true = Exp(e) * q_hat`` with ``e`` in the body frame.
"""

from __future__ import annotations

import numpy as np
import pytest

from GenADCS import OnboardInputs
from GenADCS import (
    DE421,
    AttitudeSolver,
    AttitudeState,
    CoupledDOP853Propagator,
    CoupledRK4Propagator,
    CoupledSolver,
    DynamicsConfig,
    Environment,
    KeplerianOrbitalPropagator,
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
from GenADCS.backends.python.environment.ephemeris import BODY_SUN
from GenADCS.backends.python.hardware.ADCS_subsystem import ADCSSubsystem, OrbitGNSS
from GenADCS.backends.python.hardware.ADCS_subsystem.estimator.attitude_estimator import (
    AttitudeBatchedUKF,
    AttitudeEKF,
    AttitudeMEKF,
    AttitudeSequentialSRUKF,
    AttitudeSequentialUKF,
    AugmentedAttitudeMEKF,
    AugmentedAttitudeSRUKF,
    AugmentedAttitudeUKF,
)
from GenADCS.backends.python.hardware.ADCS_subsystem.sensors import (
    GNSS,
    FineEarthSensor,
    FineSunSensor,
    Gyroscope,
)
from GenADCS.backends.python.helpers.math.time.conversions import utc_jd_to_tdb_jd

BACKENDS = ("Python", "C", "Rust")
ESTIMATORS = {
    "mekf": AttitudeMEKF,
    "ekf": AttitudeEKF,
    "ukf": AttitudeSequentialUKF,
    "srukf": AttitudeSequentialSRUKF,
    "batched_ukf": AttitudeBatchedUKF,
    "augmented_mekf": AugmentedAttitudeMEKF,
    "augmented_ukf": AugmentedAttitudeUKF,
    "augmented_srukf": AugmentedAttitudeSRUKF,
}
SOLVERS = ("rk4", "dop853", "separate")
IDENTITY = np.array([1.0, 0.0, 0.0, 0.0])
MOUNT = np.array([np.cos(np.pi / 4), 0.0, -np.sin(np.pi / 4), 0.0])  # sensor z = body +x
FOV = np.deg2rad(30.0)
SIGMA = 0.01  # initial attitude 1-sigma per axis, rad (0.57 deg)
MARGIN = 3.0
DT = 0.1
JD = 2_461_000.5
SUNLIT = np.array([-6_878_137.0, 0.0, 0.0])  # the Sun is towards -X at this epoch
ECLIPSED = -SUNLIT


def _qmul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.array(
        [
            a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3],
            a[0] * b[1] + a[1] * b[0] + a[2] * b[3] - a[3] * b[2],
            a[0] * b[2] - a[1] * b[3] + a[2] * b[0] + a[3] * b[1],
            a[0] * b[3] + a[1] * b[2] - a[2] * b[1] + a[3] * b[0],
        ]
    )


def _qexp(v: np.ndarray) -> np.ndarray:
    angle = float(np.linalg.norm(v))
    if angle < 1e-300:
        return IDENTITY.copy()
    return np.concatenate(([np.cos(angle / 2)], np.sin(angle / 2) / angle * v))


def _rotm(q: np.ndarray) -> np.ndarray:
    w, x, y, z = q / np.linalg.norm(q)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ]
    )


def _angles(q: np.ndarray, direction: np.ndarray) -> np.ndarray:
    s = _rotm(MOUNT) @ (_rotm(q) @ direction)
    return np.array([np.arctan2(s[0], s[2]), np.arctan2(s[1], s[2])])


def _pointing(direction: np.ndarray, off_boresight: float = 0.0) -> np.ndarray:
    """Attitude that puts ``direction`` at ``off_boresight`` rad from the sensor axis.

    The offset is about body y, so it shows on the first sensor angle only.
    """
    d = direction / np.linalg.norm(direction)
    x = np.array([1.0, 0.0, 0.0])  # the boresight in the body frame
    axis = np.cross(d, x)
    if np.linalg.norm(axis) < 1e-12:
        axis = np.array([0.0, 0.0, 1.0])
    angle = np.arccos(np.clip(d @ x, -1.0, 1.0))
    q = _qexp(-angle * axis / np.linalg.norm(axis))
    if np.linalg.norm(_rotm(q) @ d - x) > 1e-9:
        q = _qexp(angle * axis / np.linalg.norm(axis))
    assert np.linalg.norm(_rotm(q) @ d - x) < 1e-9
    q = _qmul(_qexp(np.array([0.0, off_boresight, 0.0])), q)
    assert abs(abs(_angles(q, d)[0]) - abs(off_boresight)) < 1e-9
    return q


def _sun_direction(position: np.ndarray) -> np.ndarray:
    sun = 1000.0 * np.asarray(DE421().position(BODY_SUN, utc_jd_to_tdb_jd(JD)))
    return sun - position


def _covariance(kind: str, q: np.ndarray) -> np.ndarray:
    attitude = np.eye(3) * SIGMA**2
    if kind != "ekf":
        return np.diag([SIGMA**2] * 3 + [1e-8] * 3)
    # The EKF carries the covariance of the quaternion itself. Lift the
    # rotation-error covariance with d(Exp(e) * q)/de by finite differences.
    lift = np.zeros((4, 3))
    for axis in range(3):
        e = np.zeros(3)
        e[axis] = 1e-6
        lift[:, axis] = (_qmul(_qexp(e), q) - _qmul(_qexp(-e), q)) / 2e-6
    covariance = np.zeros((7, 7))
    covariance[:4, :4] = lift @ attitude @ lift.T
    covariance[4:, 4:] = np.eye(3) * 1e-8
    return covariance


def _solver(kind: str, tf: float):
    if kind == "rk4":
        return CoupledSolver(CoupledRK4Propagator(dt=DT), tf=tf, progress=False)
    if kind == "dop853":
        return CoupledSolver(CoupledDOP853Propagator(dt=DT), tf=tf, progress=False)
    return Solver(
        orbital=OrbitalSolver(KeplerianOrbitalPropagator(DT)),
        attitude=AttitudeSolver(RK4AttitudePropagator(DT)),
        tf=tf,
    )


def _run(
    backend: str,
    q_true: np.ndarray,
    q_estimate: np.ndarray,
    *,
    estimator: str = "mekf",
    solver: str = "rk4",
    sun: bool = False,
    position: np.ndarray = SUNLIT,
    rates: tuple[float, float, float] = (0.0, 0.0, 0.0),
    estimate_rate: tuple[float, float, float] | None = None,
    tf: float = 2.0,
    via_record: bool = False,
    orbit: bool = False,
    use_estimated_orbit: bool = False,
    gnss_bias: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    sensor_type = FineSunSensor if sun else FineEarthSensor
    name = "fine_sun_sensor" if sun else "fine_earth_sensor"
    sensors = [
        Gyroscope(np.zeros(3), IDENTITY, IDENTITY, 10.0, np.eye(3) * 1e-12, np.zeros(3)),
        sensor_type(
            np.zeros(3), MOUNT, IDENTITY, np.eye(2) * 1e-8, np.zeros(2), np.array([FOV, FOV])
        ),
    ]
    fields = [
        "expected_reading_missing",
        "estimated_attitude",
        "estimated_attitude_covariance",
        "satellite_position",
        f"{name}_reading",
    ]
    if orbit:
        bias = np.zeros(6) if gnss_bias is None else gnss_bias
        sensors.append(GNSS(np.diag([100.0**2] * 3 + [0.1**2] * 3), bias))
        fields += ["estimated_position", "gnss_reading"]
    requested = fields[1:] if via_record else fields
    filter_ = ESTIMATORS[estimator](
        q_estimate,
        np.asarray(rates if estimate_rate is None else estimate_rate, dtype=float),
        _covariance(estimator, q_estimate),
        1e-12,
        **({"record": ("expected_reading_missing",)} if via_record else {}),
    )
    satellite = Satellite(
        geometry=SatelliteGeometry(mass=4.0, inertia=np.eye(3) * 0.03, panels=[]),
        adcs=ADCSSubsystem(
            sensors=sensors,
            estimator=filter_,
            N=1,
            orbit_estimator=OrbitGNSS() if orbit else None,
            use_estimated_orbit=use_estimated_orbit,
        ),
    )
    speed = 7_612.6 * np.sign(position[0])
    state = State(
        attitude=AttitudeState(orientation=tuple(q_true), rates=rates),
        orbit=OrbitalState.from_cartesian(
            position=tuple(position), velocity=(0.0, speed, 0.0), julian_date=JD
        ),
    )
    result = simulate(
        satellite,
        Environment(ephemeris=DE421()) if sun else Environment(),
        DynamicsConfig(forces=[], torques=[]),
        state,
        _solver(solver, tf),
        backend=backend,
        seed=3,
        resultsformat=ResultsFormat(**{field: True for field in requested}),
        onboard_inputs=OnboardInputs(orbit="estimated" if use_estimated_orbit else "ideal"),
    )
    run = result.satellites["sat_000"]
    out = {field: np.asarray(run.fields[field], dtype=float) for field in fields}
    out["reading"] = out[f"{name}_reading"]
    assert out["expected_reading_missing"].shape == (round(tf / DT) + 1, 1)
    return out


def _reference_counts(out: dict[str, np.ndarray], sun: bool = False) -> np.ndarray:
    """The rule applied to the recorded estimate, with a finite-difference spread."""
    counts = np.zeros(len(out["reading"]))
    count = 0.0
    for row in range(len(counts)):
        q = out["estimated_attitude"][row]
        covariance = out["estimated_attitude_covariance"][row].reshape(3, 3)
        position = out["satellite_position"][row]
        direction = _sun_direction(position) if sun else -position
        direction = direction / np.linalg.norm(direction)
        jacobian = np.zeros((2, 3))
        for axis in range(3):
            e = np.zeros(3)
            e[axis] = 1e-6
            jacobian[:, axis] = (
                _angles(_qmul(_qexp(e), q), direction)
                - _angles(_qmul(_qexp(-e), q), direction)
            ) / 2e-6
        spread = np.sqrt(np.diag(jacobian @ covariance @ jacobian.T))
        slack = FOV - np.abs(_angles(q, direction)) - MARGIN * spread
        # Do not let a rounding-level difference in the threshold decide a row.
        assert np.all(np.abs(slack) > 1e-7)
        expected = bool(np.all(slack > 0.0))
        arrived = bool(np.all(np.isfinite(out["reading"][row])))
        count = count + 1.0 if expected and not arrived else 0.0
        counts[row] = count
    return counts


NADIR = -SUNLIT


@pytest.mark.parametrize("estimator", tuple(ESTIMATORS))
@pytest.mark.parametrize("backend", BACKENDS)
def test_count_grows_while_the_estimate_expects_a_reading_that_never_comes(
    backend: str, estimator: str
) -> None:
    # The estimate has nadir on boresight; in truth it is 50 deg off, outside
    # the 30 deg field of view, so no reading ever arrives.
    q_estimate = _pointing(NADIR)
    q_true = _qmul(_qexp(np.array([0.0, np.deg2rad(50.0), 0.0])), q_estimate)
    out = _run(backend, q_true, q_estimate, estimator=estimator)
    assert not np.isfinite(out["reading"]).any()
    np.testing.assert_array_equal(
        out["expected_reading_missing"][:, 0], np.arange(1.0, 22.0)
    )


@pytest.mark.parametrize("solver", SOLVERS)
@pytest.mark.parametrize("backend", BACKENDS)
def test_count_and_orbit_estimate_are_recorded_together(backend: str, solver: str) -> None:
    # Both take columns at the end of the estimate record: the count must stay
    # the same and the pass-through orbit estimate must equal the GNSS reading.
    q_estimate = _pointing(NADIR)
    q_true = _qmul(_qexp(np.array([0.0, np.deg2rad(50.0), 0.0])), q_estimate)
    out = _run(backend, q_true, q_estimate, solver=solver, orbit=True)
    assert not np.isfinite(out["reading"]).any()
    np.testing.assert_array_equal(
        out["expected_reading_missing"][:, 0], np.arange(1.0, 22.0)
    )
    gnss = out["gnss_reading"]
    assert np.isfinite(gnss).all()
    np.testing.assert_array_equal(out["estimated_position"], gnss[:, :3])


@pytest.mark.parametrize("estimator", tuple(ESTIMATORS))
@pytest.mark.parametrize("backend", BACKENDS)
def test_count_stays_zero_inside_the_three_sigma_margin(
    backend: str, estimator: str
) -> None:
    # The estimate has nadir 29 deg off boresight. With a 0.57 deg spread,
    # 29 + 3 * 0.57 = 30.7 deg is past the 30 deg edge: no reading is expected.
    # At 25 deg, 25 + 1.7 = 26.7 deg is inside and the silence is counted.
    q_true = _pointing(NADIR, np.deg2rad(50.0))
    near_edge = _run(backend, q_true, _pointing(NADIR, np.deg2rad(29.0)), estimator=estimator)
    assert not np.isfinite(near_edge["reading"]).any()
    assert np.all(near_edge["expected_reading_missing"] == 0.0)
    inside = _run(backend, q_true, _pointing(NADIR, np.deg2rad(25.0)), estimator=estimator)
    np.testing.assert_array_equal(
        inside["expected_reading_missing"][:, 0], np.arange(1.0, 22.0)
    )


@pytest.mark.parametrize("solver", SOLVERS)
@pytest.mark.parametrize("backend", BACKENDS)
def test_count_stays_zero_while_tracking(backend: str, solver: str) -> None:
    q = _pointing(NADIR, np.deg2rad(10.0))
    out = _run(backend, q, q, solver=solver)
    assert np.isfinite(out["reading"]).all()
    assert np.all(out["expected_reading_missing"] == 0.0)


@pytest.mark.parametrize("backend", BACKENDS)
def test_count_stays_zero_when_the_estimate_also_has_the_target_out_of_view(
    backend: str,
) -> None:
    q = _pointing(NADIR, np.deg2rad(50.0))
    out = _run(backend, q, q)
    assert not np.isfinite(out["reading"]).any()
    assert np.all(out["expected_reading_missing"] == 0.0)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("use_estimated", [True, False])
@pytest.mark.parametrize("solver", SOLVERS)
def test_sun_counter_uses_selected_orbit_while_sensor_stays_eclipsed(
    backend: str, use_estimated: bool, solver: str
) -> None:
    # True position is in eclipse. The biased GNSS solution puts the Sun
    # on boresight and the spacecraft on the day side.
    q = _pointing(_sun_direction(SUNLIT))
    out = _run(
        backend, q, q, solver=solver, sun=True, position=ECLIPSED, tf=0.2, orbit=True,
        use_estimated_orbit=use_estimated,
        gnss_bias=np.concatenate((SUNLIT - ECLIPSED, np.zeros(3))),
    )
    assert np.isnan(out["reading"]).all()
    counts = [1, 2, 3] if use_estimated else [0, 0, 0]
    np.testing.assert_array_equal(out["expected_reading_missing"][:, 0], counts)


@pytest.mark.parametrize("backend", BACKENDS)
def test_sun_sensor_counts_in_sunlight_but_not_in_eclipse(backend: str) -> None:
    # Same wrong estimate on both sides of the orbit: Sun on boresight in the
    # estimate, 50 deg off in truth. In eclipse the filter knows that no
    # reading can come, so nothing is counted.
    for position, counted in ((SUNLIT, True), (ECLIPSED, False)):
        q_estimate = _pointing(_sun_direction(position))
        q_true = _qmul(_qexp(np.array([0.0, np.deg2rad(50.0), 0.0])), q_estimate)
        out = _run(backend, q_true, q_estimate, sun=True, position=position)
        assert not np.isfinite(out["reading"]).any()
        expected = np.arange(1.0, 22.0) if counted else np.zeros(21)
        np.testing.assert_array_equal(out["expected_reading_missing"][:, 0], expected)
    # In eclipse with a correct estimate the Sun sensor is silent and not counted.
    q = _pointing(_sun_direction(ECLIPSED))
    out = _run(backend, q, q, sun=True, position=ECLIPSED)
    assert not np.isfinite(out["reading"]).any()
    assert np.all(out["expected_reading_missing"] == 0.0)


@pytest.mark.parametrize("solver", SOLVERS)
@pytest.mark.parametrize("backend", BACKENDS)
def test_sweep_into_view_counts_then_resets(backend: str, solver: str) -> None:
    # The spacecraft turns about body y at 2 deg/s, which brings nadir towards
    # the boresight. In truth nadir starts 60 deg off; the estimate is 20 deg
    # ahead and knows the rate. The estimate is inside by the margin from
    # about 6 s and the truth is in view from 15 s.
    rate = (0.0, np.deg2rad(2.0), 0.0)
    q_true = _pointing(NADIR, np.deg2rad(60.0))
    q_estimate = _pointing(NADIR, np.deg2rad(40.0))
    out = _run(backend, q_true, q_estimate, solver=solver, rates=rate, tf=20.0)
    counts = out["expected_reading_missing"][:, 0]
    np.testing.assert_array_equal(counts, _reference_counts(out))
    seen = np.isfinite(out["reading"]).all(axis=1)
    first_seen = int(np.argmax(seen))
    assert 140 <= first_seen <= 160  # (60 - 30) deg / 2 deg/s = 15 s
    assert np.all(counts[:40] == 0.0)  # estimate still outside the margin
    assert 80.0 <= counts.max() <= 100.0  # about (20 - 1.7) deg / 2 deg/s = 9 s
    assert counts[first_seen - 1] == counts.max()
    assert np.all(counts[first_seen:] == 0.0)


@pytest.mark.parametrize("backend", BACKENDS)
def test_estimator_record_requests_the_field(backend: str) -> None:
    q_estimate = _pointing(NADIR)
    q_true = _qmul(_qexp(np.array([0.0, np.deg2rad(50.0), 0.0])), q_estimate)
    out = _run(backend, q_true, q_estimate, via_record=True, tf=0.5)
    np.testing.assert_array_equal(
        out["expected_reading_missing"][:, 0], np.arange(1.0, 7.0)
    )


@pytest.mark.parametrize("backend", BACKENDS)
def test_field_needs_an_estimator(backend: str) -> None:
    satellite = Satellite(
        geometry=SatelliteGeometry(mass=4.0, inertia=np.eye(3) * 0.03, panels=[]),
        adcs=ADCSSubsystem(
            sensors=[
                FineEarthSensor(
                    np.zeros(3), MOUNT, IDENTITY, np.eye(2) * 1e-8, np.zeros(2), np.array([FOV, FOV])
                )
            ],
            N=1,
        ),
    )
    state = State(
        attitude=AttitudeState(orientation=tuple(IDENTITY), rates=(0.0, 0.0, 0.0)),
        orbit=OrbitalState.from_cartesian(
            position=tuple(SUNLIT), velocity=(0.0, -7_612.6, 0.0), julian_date=JD
        ),
    )
    with pytest.raises(ValueError, match="requires an estimator"):
        simulate(
            satellite,
            Environment(),
            DynamicsConfig(forces=[], torques=[]),
            state,
            _solver("rk4", 0.5),
            backend=backend,
            resultsformat=ResultsFormat(expected_reading_missing=True),
        )


@pytest.mark.parametrize("backend", BACKENDS)
def test_core_estimate_fields_record_nan_without_an_estimator(
    backend: str,
) -> None:
    # Requesting a core estimate field with no estimator records NaN rows at
    # the standard widths instead of raising, on every backend.
    satellite = Satellite(
        geometry=SatelliteGeometry(mass=4.0, inertia=np.eye(3) * 0.03, panels=[]),
        adcs=ADCSSubsystem(
            sensors=[
                FineEarthSensor(
                    np.zeros(3), MOUNT, IDENTITY, np.eye(2) * 1e-8, np.zeros(2), np.array([FOV, FOV])
                )
            ],
            N=1,
        ),
    )
    state = State(
        attitude=AttitudeState(orientation=tuple(IDENTITY), rates=(0.0, 0.0, 0.0)),
        orbit=OrbitalState.from_cartesian(
            position=tuple(SUNLIT), velocity=(0.0, -7_612.6, 0.0), julian_date=JD
        ),
    )
    result = simulate(
        satellite,
        Environment(),
        DynamicsConfig(forces=[], torques=[]),
        state,
        _solver("rk4", 0.5),
        backend=backend,
        resultsformat=ResultsFormat(
            estimated_attitude=True,
            estimated_covariance=True,
            expected_reading_missing=True,
        ),
    )
    run = result.satellites["sat_000"]
    attitude = np.asarray(run.fields["estimated_attitude"], dtype=float)
    covariance = np.asarray(run.fields["estimated_covariance"], dtype=float)
    missing = np.asarray(run.fields["expected_reading_missing"], dtype=float)
    rows = round(0.5 / DT) + 1
    assert attitude.shape == (rows, 4)
    assert covariance.shape == (rows, 36)
    assert missing.shape == (rows, 1)
    assert np.isnan(attitude).all()
    assert np.isnan(covariance).all()
    assert np.isnan(missing).all()
