"""Sensor measurements with realistic noise through simulate().

Approach. A seeded run must give every backend the same noise draws, so the
readings are compared directly (rounding-level tolerance) and a controller
that acts on the noisy readings then gives the same closed loop. That the
streams are sound, not just equal to each other, is checked separately on
each backend's own output, with no reference: the residual ``reading - clean``
must have the configured mean (zero) and standard deviation, within the
sampling error of the 201 samples, and a different seed must change it. If a
backend ever stops sharing the stream, the direct comparison fails and the
statistics tell whether its noise is still correct, so the failure points at
stream order and not at noise level.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from GenADCS import ADCSSubsystem, Magnetorquer, Satellite, SatelliteGeometry
from GenADCS.backends.python.hardware import ADCSMode, ADCSStateMachine, BDot
from GenADCS.backends.python.hardware.ADCS_subsystem.goals import NoGoal
from GenADCS.backends.python.hardware.ADCS_subsystem.sensors import (
    GNSS,
    AutonomousStarTracker,
    CoarseSunSensor,
    Gyroscope,
    Magnetometer,
)

from ._harness import (
    IDENTITY,
    NATIVE,
    STATE_TOL,
    Case,
    assert_fields_match,
    environment,
    fmt,
    initial_state,
    make_solver,
    no_disturbances,
    run_case,
)

GYRO_STD = 1e-4  # rad/s
MAG_STD = 5e-8  # T
STAR_STD = 5e-5  # rad
GNSS_POS_STD, GNSS_VEL_STD = 5.0, 0.05  # m, m/s
TF, DT = 100.0, 0.5
ROWS = int(TF / DT) + 1
READING_FIELDS = (
    "gyroscope_reading",
    "magnetometer_reading",
    "autonomous_star_tracker_reading",
    "coarse_sun_sensor_reading",
    "gnss_reading",
)
CLEAN_FIELDS = tuple(f.replace("_reading", "_clean") for f in READING_FIELDS)


def _sensors() -> list:
    zeros = np.zeros(3)
    return [
        Gyroscope(zeros, IDENTITY, IDENTITY, 10.0, GYRO_STD**2 * np.eye(3), zeros),
        Magnetometer(zeros, IDENTITY, IDENTITY, 1e-3, MAG_STD**2 * np.eye(3), zeros),
        AutonomousStarTracker(zeros, IDENTITY, IDENTITY, 10.0, STAR_STD**2 * np.eye(3), zeros),
        CoarseSunSensor(zeros, IDENTITY, IDENTITY, np.array([1.0, 0.0, 0.0]), 1.0, 10.0, 1e-6, 0.0, np.pi / 2),
        GNSS(np.diag([GNSS_POS_STD**2] * 3 + [GNSS_VEL_STD**2] * 3), np.zeros(6)),
    ]


def _open_loop(seed: int) -> Case:
    return Case(
        Satellite(SatelliteGeometry(6.0, np.diag((0.08, 0.06, 0.03)), []), adcs=ADCSSubsystem(sensors=_sensors(), N=1)),
        environment(ephemeris=True),
        no_disturbances(),
        initial_state(rates=(0.02, -0.01, 0.015)),
        make_solver("rk4", DT, TF),
        fmt(N=1, **{name: True for name in READING_FIELDS + CLEAN_FIELDS}),
        seed=seed,
    )


def _open(seed: int, backend: str) -> dict[str, np.ndarray]:
    return run_case(f"noise-open-{seed}", lambda: _open_loop(seed), backend)


@pytest.mark.parametrize("backend", NATIVE)
@pytest.mark.parametrize("field", READING_FIELDS)
def test_seeded_readings_match_python(field: str, backend: str) -> None:
    ref = _open(42, "Python")
    act = _open(42, backend)
    # The noise is 5e-8 T on a 4e-5 T field and 1e-4 rad/s on a 2e-2 rad/s
    # rate, so a stream that differed would show at 1e-9 relative and above;
    # equal streams add the same draw to the same truth, leaving only the
    # truth's own rounding (1e-13 relative).
    np.testing.assert_allclose(act[field], ref[field], rtol=1e-11, atol=1e-14, err_msg=f"{backend} {field}")


def _residual(run: dict[str, np.ndarray], reading: str) -> np.ndarray:
    clean = run[reading.replace("_reading", "_clean")].reshape(ROWS, -1)
    data = run[reading].reshape(ROWS, -1)
    return data - clean


STAT_CHECKS = (
    ("gyroscope_reading", slice(0, 3), GYRO_STD),
    ("magnetometer_reading", slice(0, 3), MAG_STD),
    ("gnss_reading", slice(0, 3), GNSS_POS_STD),
    ("gnss_reading", slice(3, 6), GNSS_VEL_STD),
)


@pytest.mark.parametrize("backend", ("Python", *NATIVE))
@pytest.mark.parametrize(("field", "cols", "sigma"), STAT_CHECKS, ids=[f"{f}-{c.start}" for f, c, _ in STAT_CHECKS])
def test_noise_statistics(field: str, cols: slice, sigma: float, backend: str) -> None:
    res = _residual(_open(42, backend), field)[:, cols]
    n = res.shape[0]
    # Five standard errors of the mean and of the standard deviation (Gaussian).
    assert np.all(np.abs(res.mean(axis=0)) < 5.0 * sigma / math.sqrt(n)), f"mean {res.mean(axis=0)}"
    ratio = res.std(axis=0, ddof=1) / sigma
    assert np.all(np.abs(ratio - 1.0) < 5.0 / math.sqrt(2.0 * (n - 1))), f"std ratio {ratio}"


@pytest.mark.parametrize("backend", ("Python", *NATIVE))
def test_seed_changes_the_noise(backend: str) -> None:
    a = _residual(_open(42, backend), "gyroscope_reading")
    b = _residual(_open(43, backend), "gyroscope_reading")
    assert np.max(np.abs(a - b)) > 0.5 * GYRO_STD


# ------------------------------------------------- a controller acting on noisy readings

def _noisy_bdot(solver: str) -> Case:
    zeros = np.zeros(3)
    sensors = [
        Magnetometer(zeros, IDENTITY, IDENTITY, 1e-3, MAG_STD**2 * np.eye(3), zeros),
        Gyroscope(zeros, IDENTITY, IDENTITY, 10.0, GYRO_STD**2 * np.eye(3), zeros),
    ]
    adcs = ADCSSubsystem(
        magnetorquers=[Magnetorquer(zeros, tuple(a), 0.3) for a in np.eye(3)],
        sensors=sensors,
        N=2,
        state_machine=ADCSStateMachine(
            initial="detumble", modes=[ADCSMode("detumble", goal=NoGoal(), controller=BDot(gain=3e4))]
        ),
    )
    return Case(
        Satellite(SatelliteGeometry(6.0, np.diag((0.08, 0.06, 0.03)), []), adcs=adcs),
        environment(ephemeris=True),
        no_disturbances(),
        initial_state(rates=(0.05, -0.04, 0.03)),
        make_solver(solver, DT, 30.0),
        fmt(N=2, satellite_attitude=True, satellite_rate=True, magnetometer_reading=True,
            commanded_magnetic_dipole=True),
        seed=11,
    )


@pytest.mark.parametrize("backend", NATIVE)
@pytest.mark.parametrize("solver", ("rk4", "dop853", "split"))
def test_closed_loop_on_noisy_readings_matches_python(solver: str, backend: str) -> None:
    ref = run_case(f"noisy-bdot-{solver}", lambda: _noisy_bdot(solver), "Python")
    act = run_case(f"noisy-bdot-{solver}", lambda: _noisy_bdot(solver), backend)
    rtol, atol = STATE_TOL[solver]
    spec = {"satellite_attitude": (rtol, atol), "satellite_rate": (rtol, atol),
            "magnetometer_reading": (1e-11, 1e-14),
            # The command is the noisy field difference times 3e4 over 1 s: a
            # 5e-8 T draw is 1.5e-3 A m^2, so equal streams matter at 1e-8.
            "commanded_magnetic_dipole": (0.0, 1e-8 if solver == "dop853" else 1e-10)}
    assert_fields_match(ref, act, spec, label=f"{backend} noisy bdot {solver}")
