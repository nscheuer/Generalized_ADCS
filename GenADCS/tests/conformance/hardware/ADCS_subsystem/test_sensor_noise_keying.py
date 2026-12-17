"""Direct and simulated sensor noise follow the documented Philox layout on every backend.

The reference is a Philox4x32-10 + Box-Muller written here from the Random123
specification, independent of all three backends: the noise of sensor ``i``
at subsystem tick ``t`` is ``L z`` with ``z`` drawn from key = seed and
counter = (tick low, tick high, i, block), where ``i`` is the sensor's
position in ``adcs.sensors``. Direct reads use instrument-specific streams.
"""

from __future__ import annotations

import math
from importlib import import_module

import numpy as np
import pytest

from GenADCS import (
    AttitudeState,
    CoupledRK4Propagator,
    CoupledSolver,
    DynamicsConfig,
    Environment,
    OrbitalState,
    ResultsFormat,
    Satellite,
    SatelliteGeometry,
    State,
    simulate,
)
from GenADCS.backends.python.hardware.ADCS_subsystem import ADCSSubsystem
from GenADCS.backends.python.hardware.ADCS_subsystem.sensors import GNSS, Gyroscope

_MASK = 0xFFFFFFFF
DT = 0.25
GYRO_SIGMA = (1e-3, 2e-3, 5e-4)  # list positions 0, 1 and 3
GNSS_SIGMA = 2.0  # list position 2


def _philox4x32_10(seed: int, tick: int, sensor: int, block: int) -> list[int]:
    c = [tick & _MASK, (tick >> 32) & _MASK, sensor & _MASK, block & _MASK]
    k0, k1 = seed & _MASK, (seed >> 32) & _MASK
    for _ in range(10):
        p0 = 0xD2511F53 * c[0]
        p1 = 0xCD9E8D57 * c[2]
        c = [
            ((p1 >> 32) ^ c[1] ^ k0) & _MASK,
            p1 & _MASK,
            ((p0 >> 32) ^ c[3] ^ k1) & _MASK,
            p0 & _MASK,
        ]
        k0 = (k0 + 0x9E3779B9) & _MASK
        k1 = (k1 + 0xBB67AE85) & _MASK
    return c


def _normals(seed: int, tick: int, sensor: int, count: int) -> np.ndarray:
    values: list[float] = []
    for block in range((count + 3) // 4):
        words = _philox4x32_10(seed, tick, sensor, block)
        for pair in range(2):
            u1 = (words[2 * pair] + 0.5) / 2**32
            u2 = (words[2 * pair + 1] + 0.5) / 2**32
            radius = math.sqrt(-2.0 * math.log(u1))
            values += [radius * math.cos(2 * math.pi * u2), radius * math.sin(2 * math.pi * u2)]
    return np.array(values[:count])


def test_reference_matches_random123_vector() -> None:
    assert _philox4x32_10(0, 0, 0, 0) == [0x6627E8D5, 0xE169C58D, 0xBC57AC4C, 0x9B00DBD8]


def _run(backend: str, seed: int):
    zeros3 = np.zeros(3)
    quat_id = np.array([1.0, 0.0, 0.0, 0.0])
    sensors = [
        Gyroscope(zeros3, quat_id, quat_id, 10.0, np.eye(3) * GYRO_SIGMA[0] ** 2, zeros3),
        Gyroscope(zeros3, quat_id, quat_id, 10.0, np.eye(3) * GYRO_SIGMA[1] ** 2, zeros3),
        GNSS(np.eye(6) * GNSS_SIGMA**2, np.zeros(6)),
        Gyroscope(zeros3, quat_id, quat_id, 10.0, np.eye(3) * GYRO_SIGMA[2] ** 2, zeros3),
    ]
    env = Environment()
    radius = 7_000_000.0
    speed = math.sqrt(env.planetary_body.gravitational_parameter / radius)
    state = State(
        AttitudeState([0.96, 0.1, -0.2, 0.15], [0.01, -0.02, 0.03]),
        OrbitalState.from_cartesian([radius, 0.0, 0.0], [0.0, speed, 0.0], 2451545.0),
    )
    fmt = ResultsFormat(gyroscope_clean=True, gyroscope_reading=True, gnss_clean=True, gnss_reading=True)
    satellite = Satellite(
        SatelliteGeometry(mass=10.0, inertia=np.diag([0.12, 0.15, 0.18])),
        adcs=ADCSSubsystem(N=1, sensors=sensors),
    )
    return simulate(
        satellite,
        env,
        DynamicsConfig(),
        state,
        CoupledSolver(propagator=CoupledRK4Propagator(DT), tf=3.0),
        backend=backend,
        resultsformat=fmt,
        seed=seed,
    ).satellites["sat_000"]


@pytest.mark.parametrize("seed", [0, 1, 0x0123456789ABCDEF])
@pytest.mark.parametrize("backend", ["Python", "C", "Rust"])
def test_simulate_noise_is_keyed_by_seed_tick_and_list_index(backend: str, seed: int) -> None:
    run = _run(backend, seed)
    ticks = np.rint(run.times_s / DT).astype(int).tolist()
    gyro = (run.gyroscope_reading - run.gyroscope_clean) / np.repeat(GYRO_SIGMA, 3)
    gnss = (run.gnss_reading - run.gnss_clean) / GNSS_SIGMA
    expected_gyro = np.array(
        [np.concatenate([_normals(seed, t, i, 3) for i in (0, 1, 3)]) for t in ticks]
    )
    expected_gnss = np.array([_normals(seed, t, 2, 6) for t in ticks])
    np.testing.assert_allclose(gyro, expected_gyro, rtol=0.0, atol=1e-12)
    # GNSS readings are ~7e6 m, so reading - clean carries ~1e-9 m rounding.
    np.testing.assert_allclose(gnss, expected_gnss, rtol=0.0, atol=1e-8)


def _instrument(backend: str, name: str):
    """Unit walks and isotropic noise give a direct check of the Philox keys."""
    api = import_module(f"GenADCS.backends.{backend}.hardware.ADCS_subsystem.sensors")
    bias = import_module(f"GenADCS.backends.{backend}.bias").RandomWalkBias(1.0)
    q, zero = np.array([1.0, 0.0, 0.0, 0.0]), np.zeros(3)
    axis = np.array([0.0, 0.0, 1.0])
    mount = (zero, q, q)
    build = getattr(api, name)
    if name == "GNSS":
        return build(np.eye(6), bias), (zero, zero)
    if name == "CoarseSunSensor":
        return build(*mount, axis, 5.0, 10.0, 0.01, bias, 1.0), (axis, q)
    if name in ("FineSunSensor", "FineEarthSensor"):
        return build(*mount, 0.01 * np.eye(2), bias, np.ones(2)), (axis, q)
    if name == "AutonomousStarTracker":
        return build(*mount, 100.0, 0.01 * np.eye(3), zero), (q,)
    args = {"Gyroscope": (zero,), "Magnetometer": (zero, q), "Accelerometer": (zero, zero, q)}
    return build(*mount, 100.0, 0.01 * np.eye(3), bias), args[name]


@pytest.mark.parametrize("backend", ["python", "cpp", "rust"])
@pytest.mark.parametrize(
    "name,kind,width",
    [
        ("Gyroscope", 0, 3),
        ("Magnetometer", 1, 3),
        ("AutonomousStarTracker", 2, 3),
        ("CoarseSunSensor", 3, 1),
        ("FineSunSensor", 4, 2),
        ("FineEarthSensor", 5, 2),
        ("GNSS", 6, 6),
        ("Accelerometer", 7, 3),
    ],
)
def test_direct_measurements_and_bias_walks_use_separate_device_streams(
    backend: str, name: str, kind: int, width: int,
) -> None:
    primary, args = _instrument(backend, name)
    other, _ = _instrument(backend, name)
    replay, _ = _instrument(backend, name)
    # Reordering construction or interleaving reads cannot change a device.
    assert primary.seed == 0
    seed = 0xFEDCBA9876543210
    other.seed = seed
    replay.seed = seed
    devices = [(primary, 0), (other, seed), (replay, seed)]
    for tick in range(4):
        order = devices if tick % 2 == 0 else reversed(devices)
        for device, key in order:
            expected = _normals(key, tick, 0x40000100 + kind, width)
            if name != "GNSS":
                expected *= 0.1
            if name == "CoarseSunSensor":
                expected += 5.0
            elif name == "AutonomousStarTracker":
                expected = np.r_[1.0, expected / 2.0]
                expected /= np.linalg.norm(expected)
            measured = device.noisy_biasfree_measurement(*args)
            np.testing.assert_allclose(np.atleast_1d(measured), expected, atol=1e-13, rtol=0)
            if name == "AutonomousStarTracker":
                continue
            # Advance only every other read. An explicit draw must not consume a tick.
            if tick % 2 == 0:
                device.advance_bias(1.0, np.zeros(width))
            else:
                previous = np.atleast_1d(device.bias).copy()
                device.advance_bias(1.0)
                walk = _normals(key, tick // 2, 0xC0000100 + kind, width)
                np.testing.assert_allclose(
                    np.atleast_1d(device.bias), previous + walk, atol=1e-13, rtol=0
                )
