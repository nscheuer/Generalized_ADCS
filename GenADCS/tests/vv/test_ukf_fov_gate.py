"""Independent V&V of fine Sun/Earth sensor fusion in the sequential UKF and SRUKF.

The oracle is the small numpy filter in this file: a textbook scaled unscented
transform on the 6-state error ``[delta_theta, delta_omega]`` with the plain
``atan2`` angle model, sensors fused one at a time in list order, and the
first-order covariance reset ``I + 0.5 [delta_theta x]`` after each update. It
imports no GenADCS estimator code. Truth and readings are generated here in
numpy as well; a fine sensor returns a reading only when the true direction is
inside its field of view.

The exact-reference and short acquisition cases keep both targets within 15 deg
of the sensor boresights, with both fine sensors present, on purpose: that is
where acquisition from a wide prior is quick and consistent. One longer case
puts the targets 35 to 58 deg off boresight, where a few runs take 100 or more
ticks. A single fine sensor with a gyro is covered in
``test_ukf_fine_sensor_underweighting.py``, on the observable part of the
attitude only.

Conventions: scalar-first quaternion ``q_body<-inertial``, left error
``q_true = Exp(e) * q_hat``, kinematics ``q(t + dt) = Exp(-w dt) * q(t)``.
"""

from __future__ import annotations

from functools import lru_cache
from importlib import import_module
from typing import cast

import numpy as np
import pytest

from GenADCS.backends.python.environment import Environment
from GenADCS.backends.python.environment.ephemeris import EphemerisModel
from GenADCS.backends.python.hardware.ADCS_subsystem.sensors import (
    FineEarthSensor,
    FineSunSensor,
    Gyroscope,
    Sensor,
)
from GenADCS.backends.python.hardware.ADCS_subsystem.sensors.sensor_sampling import (
    prepare_sensors,
)

IDENTITY = np.array([1.0, 0.0, 0.0, 0.0])
FES_MOUNT = np.array([np.cos(np.pi / 4), 0.0, -np.sin(np.pi / 4), 0.0])  # sensor z = body +x
FOV = np.deg2rad(60.0)
STD = {"gyro": 1e-4, "fss": 1e-3, "fes": 2e-3}
PSD = np.eye(3) * 1e-10
DT = 1.0
RATE_SIGMA = 0.002


# ---------------------------------------------------------------------------
# Independent numpy reference
# ---------------------------------------------------------------------------


def _qmul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.array(
        [
            a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3],
            a[0] * b[1] + a[1] * b[0] + a[2] * b[3] - a[3] * b[2],
            a[0] * b[2] - a[1] * b[3] + a[2] * b[0] + a[3] * b[1],
            a[0] * b[3] + a[1] * b[2] - a[2] * b[1] + a[3] * b[0],
        ]
    )


def _qinv(q: np.ndarray) -> np.ndarray:
    return np.array([q[0], -q[1], -q[2], -q[3]])


def _qexp(v: np.ndarray) -> np.ndarray:
    angle = float(np.sqrt(v @ v))
    if angle < 1e-300:
        return IDENTITY.copy()
    return np.concatenate(([np.cos(0.5 * angle)], np.sin(0.5 * angle) / angle * v))


def _qlog(q: np.ndarray) -> np.ndarray:
    q = q / np.sqrt(q @ q)
    if q[0] < 0.0:
        q = -q
    norm = float(np.sqrt(q[1:] @ q[1:]))
    if norm < 1e-300:
        return np.zeros(3)
    return 2.0 * np.arctan2(norm, q[0]) / norm * q[1:]


def _rotm(q: np.ndarray) -> np.ndarray:
    w, x, y, z = q / np.sqrt(q @ q)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ]
    )


def _wrap(a: np.ndarray) -> np.ndarray:
    return (a + np.pi) % (2.0 * np.pi) - np.pi


def _angles(q: np.ndarray, mount: np.ndarray, direction: np.ndarray) -> np.ndarray:
    s = _rotm(mount) @ (_rotm(q) @ direction)
    return np.array([np.arctan2(s[0], s[2]), np.arctan2(s[1], s[2])])


def _rotation_mean(qs: list[np.ndarray], weights: np.ndarray) -> np.ndarray:
    mean = qs[0]
    for _ in range(100):
        r = np.zeros(3)
        for q, weight in zip(qs, weights):
            r += weight * _qlog(_qmul(q, _qinv(mean)))
        mean = _qmul(_qexp(r), mean)
        mean /= np.sqrt(mean @ mean)
        if np.sqrt(r @ r) < 1e-15:
            break
    return mean


def _sigma_points(q: np.ndarray, w: np.ndarray, p: np.ndarray):
    # alpha = 1, beta = 2, kappa = 0 (the GenADCS defaults): lambda = 0.
    n = 6
    w_m = np.full(2 * n + 1, 0.5 / n)
    w_m[0] = 0.0
    w_c = w_m.copy()
    w_c[0] = 2.0
    root = np.linalg.cholesky(p) * np.sqrt(n)
    qs, ws = [q / np.sqrt(q @ q)], [w.copy()]
    for sign in (1.0, -1.0):
        for i in range(n):
            qs.append(_qmul(_qexp(sign * root[:3, i]), qs[0]))
            ws.append(w + sign * root[3:, i])
    return qs, np.array(ws), w_m, w_c


def _deviations(qs, ws, q, w) -> np.ndarray:
    return np.array(
        [np.concatenate((_qlog(_qmul(qk, _qinv(q))), wk - w)) for qk, wk in zip(qs, ws)]
    )


def _second_order_noise(q, p, mount, direction) -> np.ndarray:
    """Cross terms of ``(1/2) tr(H_a P H_b P)`` for the two fine-sensor angles.

    ``P = C C^T``; the terms are ``sum_{i<j} M_a,ij M_b,ij`` with
    ``M_a = C^T H_a C``, and ``n M_ij`` is the four-point second difference of
    the angles at ``(+-sqrt(n) c_i +- sqrt(n) c_j) / 2`` (``n`` = 6).
    """
    n = 6
    root = np.linalg.cholesky(p)[:3] * np.sqrt(n)
    center = _angles(q, mount, direction)
    extra = np.zeros((2, 2))
    for i in range(n):
        for j in range(i + 1, n):
            diff = np.zeros(2)
            for si, sj in ((0.5, 0.5), (0.5, -0.5), (-0.5, 0.5), (-0.5, -0.5)):
                moved = _qmul(_qexp(si * root[:, i] + sj * root[:, j]), q)
                diff += 4.0 * si * sj * _wrap(_angles(moved, mount, direction) - center)
            extra += np.outer(diff, diff) / n**2
    return extra


def _reference_step(q, w, p, sensors, readings, sun, nadir, underweighting=False, added=None):
    """Predict, then fuse every finite reading in list order. Returns (q, w, P, max_angle).

    ``underweighting`` adds ``_second_order_noise`` to each fine sensor's noise;
    ``tr(R + B) / tr(R)`` is appended to ``added`` when a list is given.
    """
    qs, ws, w_m, w_c = _sigma_points(q, w, p)
    q_prop = [_qmul(_qexp(-wk * DT), qk) for qk, wk in zip(qs, ws)]
    q = _rotation_mean(q_prop, w_m)
    w = w_m @ ws
    dev = _deviations(q_prop, ws, q, w)
    noise = np.zeros((6, 6))
    noise[:3, :3] = PSD * DT**3 / 3.0
    noise[:3, 3:] = noise[3:, :3] = -PSD * DT**2 / 2.0
    noise[3:, 3:] = PSD * DT
    p = (dev.T * w_c) @ dev + noise
    p = 0.5 * (p + p.T)

    max_angle = 0.0
    for name, z in zip(sensors, readings):
        if not np.all(np.isfinite(z)):
            continue
        qs, ws, w_m, w_c = _sigma_points(q, w, p)
        dx = _deviations(qs, ws, q, w)
        if name == "gyro":
            z_pts = ws.copy()
            z_mean = w_m @ z_pts
            dz, residual = z_pts - z_mean, z - z_mean
        else:
            mount, direction = (IDENTITY, sun) if name == "fss" else (FES_MOUNT, nadir)
            z_pts = np.array([_angles(qk, mount, direction) for qk in qs])
            max_angle = max(max_angle, float(np.abs(z_pts).max()))
            z_mean = _wrap(z_pts[0] + w_m @ _wrap(z_pts - z_pts[0]))
            dz, residual = _wrap(z_pts - z_mean), _wrap(z - z_mean)
        noise = np.eye(len(z)) * STD[name] ** 2
        if underweighting and name != "gyro":
            extra = _second_order_noise(q, p, mount, direction)
            if added is not None:
                added.append(np.trace(noise + extra) / np.trace(noise))
            noise = noise + extra
        s = (dz.T * w_c) @ dz + noise
        gain = np.linalg.solve(s, ((dx.T * w_c) @ dz).T).T
        delta = gain @ residual
        q = _qmul(_qexp(delta[:3]), q)
        q /= np.sqrt(q @ q)
        w = w + delta[3:]
        d = delta[:3]
        reset = np.eye(6)
        reset[:3, :3] += 0.5 * np.array(
            [[0.0, -d[2], d[1]], [d[2], 0.0, -d[0]], [-d[1], d[0], 0.0]]
        )
        p = reset @ (p - gain @ s @ gain.T) @ reset.T
        p = 0.5 * (p + p.T)
    return q, w, p, max_angle


# ---------------------------------------------------------------------------
# Scenario (numpy only)
# ---------------------------------------------------------------------------


def _unit(rng: np.random.Generator) -> np.ndarray:
    v = rng.normal(size=3)
    return v / np.linalg.norm(v)


@lru_cache(maxsize=None)
def _scenario(seed: int, sigma: float, ticks: int, off_boresight: bool = False):
    """Sun near the fine Sun sensor boresight (body +z), nadir near the fine Earth one (body +x).

    With ``off_boresight`` each target is 35 to 58 deg off its boresight instead and the
    body does not rotate, so both sensors return a reading at every tick.
    """
    rng = np.random.default_rng(9100 + seed)
    q_true = _qexp(_unit(rng) * rng.uniform(0.0, np.pi))

    def near(axis: np.ndarray) -> np.ndarray:
        # Inertial direction that the truth sees up to 15 deg off the body axis `axis`.
        tilt = _qexp(_unit(rng) * np.deg2rad(rng.uniform(0.0, 15.0)))
        return _rotm(q_true).T @ (_rotm(tilt) @ axis)

    def far(axis: np.ndarray) -> np.ndarray:
        # Inertial direction that the truth sees 35 to 58 deg off the body axis `axis`.
        perpendicular = np.cross(axis, _unit(rng))
        perpendicular /= np.linalg.norm(perpendicular)
        tilt = _qexp(perpendicular * np.deg2rad(rng.uniform(35.0, 58.0)))
        return _rotm(q_true).T @ (_rotm(tilt) @ axis)

    place = far if off_boresight else near
    sun = place(np.array([0.0, 0.0, 1.0]))
    nadir = place(np.array([1.0, 0.0, 0.0]))
    w_true = rng.normal(size=3) * (0.0 if off_boresight else 0.001)

    truth = np.empty((ticks, 4))
    readings = np.full((ticks, 7), np.nan)  # gyro 0:3, fine Sun 3:5, fine Earth 5:7
    q = q_true.copy()
    for k in range(ticks):
        q = _qmul(_qexp(-w_true * DT), q)
        q /= np.linalg.norm(q)
        truth[k] = q
        readings[k, 0:3] = w_true + rng.normal(size=3) * STD["gyro"]
        for name, mount, direction, cols in (
            ("fss", IDENTITY, sun, slice(3, 5)),
            ("fes", FES_MOUNT, nadir, slice(5, 7)),
        ):
            angles = _angles(q, mount, direction)
            noise = rng.normal(size=2) * STD[name]
            if np.all(np.abs(angles) <= FOV):  # the sensor saw the target
                readings[k, cols] = angles + noise
    error = rng.normal(size=3) * sigma
    q0 = _qmul(_qexp(-error), q_true)
    w0 = w_true - rng.normal(size=3) * RATE_SIGMA
    p0 = np.diag([sigma**2] * 3 + [RATE_SIGMA**2] * 3)
    return q0, w0, p0, truth, w_true, readings, sun, nadir


@lru_cache(maxsize=None)
def _reference_run(seed: int, sigma: float, ticks: int, with_gyro: bool):
    q, w, p, _, _, readings, sun, nadir = _scenario(seed, sigma, ticks)
    names = ("gyro", "fss", "fes") if with_gyro else ("fss", "fes")
    out = []
    widest = 0.0
    for k in range(ticks):
        z = [readings[k, 0:3], readings[k, 3:5], readings[k, 5:7]]
        q, w, p, max_angle = _reference_step(q, w, p, names, z if with_gyro else z[1:], sun, nadir)
        widest = max(widest, max_angle)
        out.append((q, w, p))
    return out, widest


# ---------------------------------------------------------------------------
# Package filters, one tick at a time
# ---------------------------------------------------------------------------


def _package_step(backend: str, kind: str, with_gyro: bool, underweighting: bool = False):
    """Return f(q, w, P, reading_row, sun, nadir) -> (q, w, P) for one backend and filter.

    ``underweighting`` is passed as ``fine_sensor_underweighting`` when it is on.
    """
    extra = {"fine_sensor_underweighting": True} if underweighting else {}
    base = f"GenADCS.backends.{backend}.hardware.ADCS_subsystem.estimator.attitude_estimator"
    fov = np.array([FOV, FOV])
    sensors: list[Sensor] = [
        Gyroscope(np.zeros(3), IDENTITY, IDENTITY, 10.0, np.eye(3) * STD["gyro"] ** 2, np.zeros(3)),
        FineSunSensor(
            np.zeros(3), IDENTITY, IDENTITY, np.eye(2) * STD["fss"] ** 2, np.zeros(2), fov
        ),
        FineEarthSensor(
            np.zeros(3), FES_MOUNT, IDENTITY, np.eye(2) * STD["fes"] ** 2, np.zeros(2), fov
        ),
    ]
    if not with_gyro:
        sensors = sensors[1:]
    config = prepare_sensors(sensors, Environment(ephemeris=cast(EphemerisModel, object())))
    first = 0 if with_gyro else 3

    if backend == "python":
        name = "attitude_sequential_ukf" if kind == "ukf" else "attitude_sequential_srukf"
        step = import_module(f"{base}.{name}").step

        def run(q, w, p, row, sun, nadir):
            refs = np.array([np.zeros(3), sun, nadir])
            return step(q, w, p, PSD, DT, row[first:], config, references=refs, **extra)

        return run
    if backend == "rust":
        step = getattr(import_module(base), f"{kind}_step")

        def run(q, w, p, row, sun, nadir):
            refs = np.array([np.zeros(3), sun, nadir])
            return step(q, w, p, PSD, DT, row[first:], config, refs, **extra)

        return run

    native = import_module(f"{base}._attitude_estimator")
    step = getattr(native, f"{kind}_step")

    def run(q, w, p, row, sun, nadir):
        native_sensors = []
        for i, sensor in enumerate(sensors):
            item = native.Sensor()
            item.code = int(config[0][i])
            item.offset = int(config[9][i])
            item.orientation = np.asarray(sensor.orientation, float)
            chol = np.zeros((3, 3))
            width = 3 if item.code == 0 else 2
            chol[:width, :width] = sensor.noise_cholesky
            item.noise_cholesky = chol
            if item.code != 0:
                item.fov = fov
                item.reference = sun if item.code == 4 else nadir
            native_sensors.append(item)
        return step(q, w, p, PSD, DT, row[first:], native_sensors, **extra)

    return run


def _angle(qa: np.ndarray, qb: np.ndarray) -> float:
    return float(np.linalg.norm(_qlog(_qmul(np.asarray(qa), _qinv(np.asarray(qb))))))


BACKENDS = ("python", "cpp", "rust")
FILTERS = ("ukf", "srukf")


@pytest.mark.parametrize("kind", FILTERS)
@pytest.mark.parametrize("backend", BACKENDS)
def test_first_fine_sensor_update_matches_numpy_reference(backend: str, kind: str) -> None:
    """One tick, fine Sun + fine Earth sensor, prior sigma 0.5 rad per axis."""
    sigma = 0.5
    run = _package_step(backend, kind, with_gyro=False)
    for seed in range(6):
        q, w, p, _, _, readings, sun, nadir = _scenario(seed, sigma, 1)
        reference, widest = _reference_run(seed, sigma, 1, False)
        # Some sigma point predicts the target outside the field of view; the reading exists.
        assert widest > FOV
        assert np.all(np.isfinite(readings[0, 3:]))
        q1, w1, p1 = run(q, w, p, readings[0], sun, nadir)
        q_ref, w_ref, p_ref = reference[0]
        assert _angle(q1, q_ref) < 1e-9
        np.testing.assert_allclose(w1, w_ref, atol=1e-9)
        np.testing.assert_allclose(p1, p_ref, atol=1e-8 * np.abs(p_ref).max())


@pytest.mark.parametrize("kind", FILTERS)
@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("sigma", (0.5, 1.0))
def test_gyro_sun_earth_acquisition_from_wide_prior(backend: str, kind: str, sigma: float) -> None:
    """20 seeds, gyro + fine Sun + fine Earth, prior sigma 0.5 rad (30 ticks) or 1 rad (60 ticks).

    At 1 rad the sigma-spread limit engages and one seed needs more than 30 ticks
    (0.83 deg at tick 30), so that case runs longer.
    """
    ticks, seeds = (30 if sigma == 0.5 else 60), 20
    run = _package_step(backend, kind, with_gyro=True)
    final_errors = []
    nees = []
    for seed in range(seeds):
        q, w, p, truth, w_true, readings, sun, nadir = _scenario(seed, sigma, ticks)
        prior_trace = np.trace(p[:3, :3])
        for k in range(ticks):
            q, w, p = run(q, w, p, readings[k], sun, nadir)
            q, w, p = np.asarray(q), np.asarray(w), np.asarray(p)
        # The fine sensors were fused: the attitude covariance collapsed.
        assert np.trace(p[:3, :3]) < 1e-4 * prior_trace
        if sigma == 0.5:
            # Same answer as the independent filter. (At 1 rad the GenADCS sigma-offset
            # limit engages, which the textbook reference does not model.)
            reference, widest = _reference_run(seed, sigma, ticks, True)
            assert widest > FOV
            assert _angle(q, reference[-1][0]) < 1e-7
        error = np.concatenate((_qlog(_qmul(truth[-1], _qinv(q))), w_true - w))
        final_errors.append(np.degrees(np.linalg.norm(error[:3])))
        nees.append(float(error @ np.linalg.solve(p, error)))
    # Converged and statistically consistent: 6 degrees of freedom, so the NEES median is
    # near 5.3 and its mean near 6. From 1 rad a few seeds stay overconfident for some tens
    # of ticks after they converge, so only the median is checked there.
    assert max(final_errors) < 0.5
    assert 1.0 < np.median(nees) < 12.0
    if sigma == 0.5:
        assert 3.0 < np.mean(nees) < 12.0


@pytest.mark.parametrize("kind", FILTERS)
@pytest.mark.parametrize("backend", BACKENDS)
def test_gyro_sun_earth_acquisition_with_targets_off_boresight(backend: str, kind: str) -> None:
    """20 seeds, prior sigma 1 rad, both targets 35 to 58 deg off boresight, 500 ticks.

    Acquisition is slower and less consistent here than near boresight: after 100 ticks
    one of these seeds is still 5.6 deg off and far outside its covariance. Sigma points
    more than 90 deg from the estimate can put the target behind the sensor, where the
    two ``atan2`` angles jump. Every run recovers, so the bounds are loose and apply at
    the end only.
    """
    sigma, ticks, seeds = 1.0, 500, 20
    run = _package_step(backend, kind, with_gyro=True)
    final_errors = []
    nees = []
    for seed in range(seeds):
        q, w, p, truth, w_true, readings, sun, nadir = _scenario(seed, sigma, ticks, True)
        assert np.all(np.isfinite(readings))  # both sensors see their target at every tick
        prior_trace = np.trace(p[:3, :3])
        for k in range(ticks):
            q, w, p = run(q, w, p, readings[k], sun, nadir)
            q, w, p = np.asarray(q), np.asarray(w), np.asarray(p)
        assert np.trace(p[:3, :3]) < 1e-4 * prior_trace
        error = np.concatenate((_qlog(_qmul(truth[-1], _qinv(q))), w_true - w))
        final_errors.append(np.degrees(np.linalg.norm(error[:3])))
        nees.append(float(error @ np.linalg.solve(p, error)))
    assert max(final_errors) < 1.0
    assert np.median(final_errors) < 0.1
    assert 1.0 < np.median(nees) < 12.0
