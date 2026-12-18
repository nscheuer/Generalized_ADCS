"""``fine_sensor_no_reading_update`` through ``simulate()`` on every backend.

Each case is built so that the answer follows from the geometry alone. The
estimate puts the target on the sensor axis; the true target is 50 degrees off
it, outside the 30 degree field of view, so no reading arrives. With the
switch the estimate must stop predicting the target in view; without it, or
when the silence has another cause (eclipse), nothing may change.

The field of view and the angle to its nearest bounding plane are written
here in numpy. Conventions: scalar-first ``q_body<-inertial``.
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
from GenADCS.backends.python.hardware.ADCS_subsystem import ADCSSubsystem
from GenADCS.backends.python.hardware.ADCS_subsystem.estimator.attitude_estimator import (
    AttitudeSequentialSRUKF,
    AttitudeSequentialUKF,
)
from GenADCS.backends.python.hardware.ADCS_subsystem.sensors import (
    FineEarthSensor,
    FineSunSensor,
    Gyroscope,
)
from GenADCS.backends.python.hardware.ADCS_subsystem.state_machine import ADCSMode, ADCSStateMachine
from GenADCS.backends.python.helpers.math.time.conversions import utc_jd_to_tdb_jd

BACKENDS = ("Python", "C", "Rust")
ESTIMATORS = {"ukf": AttitudeSequentialUKF, "srukf": AttitudeSequentialSRUKF}
SOLVERS = ("rk4", "dop853", "separate")
IDENTITY = np.array([1.0, 0.0, 0.0, 0.0])
FOV = np.deg2rad(30.0)
SIGMA = 0.02  # initial attitude 1-sigma per axis, rad
DT = 0.1
TF = 3.0
JD = 2_461_000.5
SUNLIT = np.array([-6_878_137.0, 0.0, 0.0])  # on the day side at this epoch
ECLIPSED = -SUNLIT  # inside the Earth's shadow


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


def _pointing(direction: np.ndarray, off_axis: float = 0.0) -> np.ndarray:
    """Attitude with ``direction`` at ``off_axis`` rad from body +z (the sensor axis)."""
    d = direction / np.linalg.norm(direction)
    z = np.array([0.0, 0.0, 1.0])
    axis = np.cross(d, z)
    if np.linalg.norm(axis) < 1e-12:
        axis = np.array([1.0, 0.0, 0.0])
    q = _qexp(np.arccos(np.clip(d @ z, -1.0, 1.0)) * axis / np.linalg.norm(axis))
    assert np.linalg.norm(_rotm(q) @ d - z) < 1e-9
    q = _qmul(_qexp(np.array([0.0, off_axis, 0.0])), q)
    s = _rotm(q) @ d
    assert abs(np.arctan2(s[0], s[2]) - off_axis) < 1e-9 and abs(s[1]) < 1e-9
    return q


def _outside_angle(q: np.ndarray, direction: np.ndarray) -> float:
    """Angle from the nearest bounding plane of the field of view, positive outside."""
    s = _rotm(q) @ (direction / np.linalg.norm(direction))
    in_view = abs(np.arctan2(s[0], s[2])) <= FOV and abs(np.arctan2(s[1], s[2])) <= FOV
    side = max(abs(s[0]), abs(s[1])) * np.cos(FOV) - s[2] * np.sin(FOV)
    assert (side <= 0.0) == in_view
    return float(np.arcsin(side))


def _sun_direction(position: np.ndarray) -> np.ndarray:
    return 1000.0 * np.asarray(DE421().position(BODY_SUN, utc_jd_to_tdb_jd(JD))) - position


def _solver(kind: str):
    if kind == "rk4":
        return CoupledSolver(CoupledRK4Propagator(dt=DT), tf=TF, progress=False)
    if kind == "dop853":
        return CoupledSolver(CoupledDOP853Propagator(dt=DT), tf=TF, progress=False)
    return Solver(
        orbital=OrbitalSolver(KeplerianOrbitalPropagator(DT)),
        attitude=AttitudeSolver(RK4AttitudePropagator(DT)),
        tf=TF,
    )


def _run(
    backend: str,
    estimator: str,
    q_true: np.ndarray,
    q_estimate: np.ndarray,
    *,
    switch: bool | None,
    sun: bool = False,
    position: np.ndarray = SUNLIT,
    solver: str = "rk4",
    by_mode: bool = False,
) -> dict[str, np.ndarray]:
    sensor_type = FineSunSensor if sun else FineEarthSensor
    name = "fine_sun_sensor_reading" if sun else "fine_earth_sensor_reading"
    sensors = [
        Gyroscope(np.zeros(3), IDENTITY, IDENTITY, 10.0, np.eye(3) * 1e-12, np.zeros(3)),
        sensor_type(
            np.zeros(3), IDENTITY, IDENTITY, np.eye(2) * 1e-8, np.zeros(2), np.array([FOV, FOV])
        ),
    ]
    filter_ = ESTIMATORS[estimator](
        q_estimate,
        np.zeros(3),
        np.diag([SIGMA**2] * 3 + [1e-8] * 3),
        1e-12,
        **({} if switch is None else {"fine_sensor_no_reading_update": switch}),
    )
    if by_mode:
        first = ESTIMATORS[estimator](*filter_.prepare())
        machine = ADCSStateMachine(
            initial="first",
            modes=[ADCSMode("first", estimator=first), ADCSMode("second", estimator=filter_)],
            timeline=[(0.5, "second")],
        )
        adcs = ADCSSubsystem(sensors=sensors, state_machine=machine, N=1)
    else:
        adcs = ADCSSubsystem(sensors=sensors, estimator=filter_, N=1)
    satellite = Satellite(
        geometry=SatelliteGeometry(mass=4.0, inertia=np.eye(3) * 0.03, panels=[]),
        adcs=adcs,
    )
    state = State(
        attitude=AttitudeState(orientation=tuple(q_true), rates=(0.0, 0.0, 0.0)),
        orbit=OrbitalState.from_cartesian(
            position=tuple(position),
            velocity=(0.0, 7_612.6 * np.sign(position[0]), 0.0),
            julian_date=JD,
        ),
    )
    fields = ("estimated_attitude", "estimated_attitude_covariance", "satellite_position", name)
    result = simulate(
        satellite,
        Environment(ephemeris=DE421()) if sun else Environment(),
        DynamicsConfig(forces=[], torques=[]),
        state,
        _solver(solver),
        backend=backend,
        seed=3,
        resultsformat=ResultsFormat(**{field: True for field in fields}),
        onboard_inputs=OnboardInputs(orbit="ideal"),
    )
    run = result.satellites["sat_000"]
    out = {field: np.asarray(run.fields[field], dtype=float) for field in fields}
    out["reading"] = out[name]
    return out


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("estimator", tuple(ESTIMATORS))
@pytest.mark.parametrize("solver", ("rk4", "dop853"))
def test_no_reading_update_follows_the_active_mode(backend: str, estimator: str, solver: str) -> None:
    # Earth is outside the real sensor's 30 degree cone, but the estimate
    # puts it 5 degrees off axis. Only the second filter uses this absence.
    nadir = -SUNLIT
    q_true = _pointing(nadir, np.deg2rad(50.0))
    q_estimate = _pointing(nadir, np.deg2rad(5.0))
    off = _run(backend, estimator, q_true, q_estimate, switch=False, solver=solver, by_mode=True)
    on = _run(backend, estimator, q_true, q_estimate, switch=True, solver=solver, by_mode=True)
    assert np.isnan(on["reading"]).all()
    before, after = off["estimated_attitude"], on["estimated_attitude"]
    np.testing.assert_array_equal(before[:5], after[:5])
    assert not np.array_equal(before[5], after[5])
    final_nadir = -on["satellite_position"][-1]
    assert _outside_angle(before[-1], final_nadir) < -np.deg2rad(20.0)
    assert _outside_angle(after[-1], final_nadir) > -np.deg2rad(0.5)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("estimator", tuple(ESTIMATORS))
@pytest.mark.parametrize("solver", SOLVERS)
def test_silent_earth_sensor_moves_the_estimate_only_with_the_switch(
    backend: str, estimator: str, solver: str
) -> None:
    nadir = -SUNLIT
    q_true = _pointing(nadir, np.deg2rad(50.0))
    q_estimate = _pointing(nadir, np.deg2rad(5.0))
    default = _run(backend, estimator, q_true, q_estimate, switch=None, solver=solver)
    off = _run(backend, estimator, q_true, q_estimate, switch=False, solver=solver)
    on = _run(backend, estimator, q_true, q_estimate, switch=True, solver=solver)
    assert np.all(np.isnan(on["reading"])) and np.all(np.isnan(off["reading"]))
    # Off is the default, and is what the filter did before.
    np.testing.assert_array_equal(default["estimated_attitude"], off["estimated_attitude"])
    np.testing.assert_array_equal(
        default["estimated_attitude_covariance"], off["estimated_attitude_covariance"]
    )
    final_nadir = -off["satellite_position"][-1]
    assert _outside_angle(off["estimated_attitude"][-1], final_nadir) < -np.deg2rad(20.0)
    # On: the estimate no longer has the Earth in view, and has turned by
    # about the 25 degrees to the edge, not by a multiple of it.
    assert _outside_angle(on["estimated_attitude"][-1], final_nadir) > -np.deg2rad(0.5)
    turned = 2.0 * np.arccos(
        min(1.0, abs(on["estimated_attitude"][-1] @ off["estimated_attitude"][-1]))
    )
    assert np.deg2rad(24.0) < turned < np.deg2rad(40.0)
    # The first sensor tick already uses the silence.
    assert not np.array_equal(on["estimated_attitude"][0], off["estimated_attitude"][0])


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("estimator", tuple(ESTIMATORS))
@pytest.mark.parametrize("solver", SOLVERS)
def test_silent_sun_sensor_is_used_in_sunlight_and_not_in_eclipse(
    backend: str, estimator: str, solver: str
) -> None:
    # SUNLIT is on the day side. ECLIPSED is behind the Earth and less than
    # 6200 km from the Earth-Sun line, well inside the shadow (the Earth's
    # radius is 6378 km and the umbra narrows by only 30 km at this distance).
    sun = _sun_direction(np.zeros(3))
    sun = sun / np.linalg.norm(sun)
    assert SUNLIT @ sun > 3.0e6
    assert ECLIPSED @ sun < -3.0e6
    assert np.linalg.norm(ECLIPSED - (ECLIPSED @ sun) * sun) < 6.2e6

    # Sunlit, Sun 50 degrees off the axis: silent because it is out of view.
    direction = _sun_direction(SUNLIT)
    q_true = _pointing(direction, np.deg2rad(50.0))
    q_estimate = _pointing(direction, np.deg2rad(5.0))
    kwargs = dict(sun=True, solver=solver)
    off = _run(backend, estimator, q_true, q_estimate, switch=False, **kwargs)
    on = _run(backend, estimator, q_true, q_estimate, switch=True, **kwargs)
    assert np.all(np.isnan(on["reading"]))
    final = _sun_direction(on["satellite_position"][-1])
    assert _outside_angle(off["estimated_attitude"][-1], final) < -np.deg2rad(20.0)
    assert _outside_angle(on["estimated_attitude"][-1], final) > -np.deg2rad(0.5)

    # Eclipsed, Sun on the sensor axis: silent because of the eclipse alone.
    direction = _sun_direction(ECLIPSED)
    q_true = _pointing(direction)
    q_estimate = _pointing(direction, np.deg2rad(5.0))
    kwargs["position"] = ECLIPSED
    off = _run(backend, estimator, q_true, q_estimate, switch=False, **kwargs)
    on = _run(backend, estimator, q_true, q_estimate, switch=True, **kwargs)
    assert np.all(np.isnan(on["reading"]))
    np.testing.assert_array_equal(on["estimated_attitude"], off["estimated_attitude"])
    np.testing.assert_array_equal(
        on["estimated_attitude_covariance"], off["estimated_attitude_covariance"]
    )
