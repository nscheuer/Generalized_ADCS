"""Independent numpy reference for ``fine_sensor_underweighting`` in the sequential UKF and SRUKF.

With the switch on, a fine Sun/Earth sensor update adds to its noise covariance
``R`` the covariance of the angle curvature that the sigma points cannot see:
the cross terms ``sum_{i<j} M_a,ij M_b,ij`` of the Gaussian second-order term
``(1/2) tr(H_a P H_b P)``, with ``P = C C^T`` and ``M_a = C^T H_a C``. There is
no tuning parameter and the switch is on by default.

The oracle is the small numpy filter in this file (no GenADCS estimator
code): a textbook scaled unscented transform on the 6-state error
``[delta_theta, delta_omega]`` with the plain ``atan2`` angle model (circular mean
of the sigma-point angles), sensors fused one at a time in list order, and the
exact covariance reset ``J_l(delta_theta)`` (left Jacobian of SO(3)) after each
update. It computes the same term from
its own Cholesky factor. Truth and readings come from a numpy scenario here as
well (20 fixed seeds); a fine sensor returns a reading only when the true
direction is inside its field of view.

Conventions: scalar-first quaternion ``q_body<-inertial``, left error
``q_true = Exp(e) * q_hat``, kinematics ``q(t + dt) = Exp(-w dt) * q(t)``.

How the cases are judged:

* gyro + fine Sun + fine Earth: the attitude is fully observable, so the total
  attitude error and the 6-state NEES are used;
* gyro + one fine sensor: the rotation about the line to the target is not
  observable, so only the observable part is used: the angle between the
  estimated and the true target direction in the body frame, and the NEES of
  that direction error in the plane perpendicular to the target (2 degrees of
  freedom).

Measurements from the Python sequential UKF with underweighting enabled

* targets 35 to 58 deg off boresight, 1 rad prior: 17 runs are below 1 deg
  within 6 ticks, the others after 16, 46 and 214 ticks; two runs are above
  the 99% NEES bound at tick 30. With the switch off it is 17
  runs within 5 ticks and the others after 57, 88 and 254 ticks, four above
  the bound;
* targets near boresight, 1 rad prior: slowest run 5 ticks, median 3; no run
  above the bound at tick 30;
* one fine Sun sensor, 1 rad prior: the Sun direction error is below 0.1 deg
  after at most 11 ticks (median 9) and ends below 0.05 deg; no run is above
  the 2-dof bound at tick 10 or 60;
* tracking from a 0.02 rad prior: the estimates differ by 2e-7 rad after 40
  ticks.

These 20 seeds are a regression set, not a measure of how often the switch
helps or of how often a 1 rad prior acquires.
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


def _left_jacobian(d: np.ndarray) -> np.ndarray:
    """Left Jacobian of SO(3): I + (1 - cos t)/t^2 [d x] + (t - sin t)/t^3 [d x]^2."""
    t = float(np.linalg.norm(d))
    k = np.array([[0.0, -d[2], d[1]], [d[2], 0.0, -d[0]], [-d[1], d[0], 0.0]])
    if t < 1e-8:
        return np.eye(3) + 0.5 * k
    return np.eye(3) + (1.0 - np.cos(t)) / t**2 * k + (t - np.sin(t)) / t**3 * k @ k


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


def _reference_step(
    q, w, p, sensors, readings, sun, nadir, underweighting=False, added=None, raw=None
):
    """Predict, then fuse every finite reading in list order. Returns (q, w, P).

    ``underweighting`` adds ``_second_order_noise`` to each fine sensor's noise;
    ``tr(R + B) / tr(R)`` is appended to ``added`` when a list is given. ``raw``
    collects, per fused sensor, the state before the update, the correction and
    the updated covariance before the reset: ``(name, q, w, P, delta, P_raw)``.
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
            z_mean = np.arctan2(w_m @ np.sin(z_pts), w_m @ np.cos(z_pts))  # circular mean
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
        p_raw = p - gain @ s @ gain.T
        if raw is not None:
            raw.append((name, q.copy(), w.copy(), p.copy(), delta.copy(), p_raw.copy()))
        q = _qmul(_qexp(delta[:3]), q)
        q /= np.sqrt(q @ q)
        w = w + delta[3:]
        d = delta[:3]
        reset = np.eye(6)
        reset[:3, :3] = _left_jacobian(d)
        p = reset @ p_raw @ reset.T
        p = 0.5 * (p + p.T)
    return q, w, p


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


# ---------------------------------------------------------------------------
# Package filters, one tick at a time
# ---------------------------------------------------------------------------


def _package_step(
    backend: str, kind: str, with_gyro: bool, underweighting: bool | None = False
):
    """Return f(q, w, P, reading_row, sun, nadir) -> (q, w, P) for one backend and filter.

    ``underweighting`` is passed as ``fine_sensor_underweighting``. ``None``
    passes nothing, so the step uses its default setting.
    """
    extra = {} if underweighting is None else {"fine_sensor_underweighting": underweighting}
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


CHI2_6_99 = 16.81  # 99% point of chi-square with 6 degrees of freedom
CHI2_2_99 = 9.21  # ... with 2 degrees of freedom
SEEDS = 20
GYRO_AND_SUN = slice(0, 5)


def _direction_error(q, p, q_true, direction):
    """Observable part with one direction sensor.

    Returns the angle (deg) between the estimated and the true target direction
    in the body frame, and the NEES of that direction error. To first order the
    true direction is ``b + e x b`` for the attitude error ``e``, so the error in
    the plane perpendicular to the estimated direction ``b`` has covariance
    ``N^T [b x] P_theta [b x]^T N`` with ``N`` a basis of that plane.
    """
    b = _rotm(q) @ direction
    b_true = _rotm(q_true) @ direction
    angle = np.arctan2(np.linalg.norm(np.cross(b, b_true)), b @ b_true)
    first = np.cross(b, [1.0, 0.0, 0.0] if abs(b[0]) < 0.9 else [0.0, 1.0, 0.0])
    first /= np.linalg.norm(first)
    plane = np.column_stack((first, np.cross(b, first)))
    delta = plane.T @ (b_true - b)
    norm = np.linalg.norm(delta)
    if norm > 0.0:
        delta *= angle / norm
    cross = np.array([[0.0, -b[2], b[1]], [b[2], 0.0, -b[0]], [-b[1], b[0], 0.0]])
    covariance = plane.T @ cross @ p[:3, :3] @ cross.T @ plane
    return np.degrees(angle), float(delta @ np.linalg.solve(covariance, delta))


def _run(run, scenario, ticks: int, sensors: slice = slice(None)):
    """Run one filter.

    Returns per tick (attitude error in deg, 6-state NEES, Sun direction error in
    deg, 2-dof NEES of the Sun direction error) and the final state.
    """
    q, w, p, truth, w_true, readings, sun, nadir = scenario
    history = []
    for k in range(ticks):
        row = readings[k].copy()
        hidden = np.ones(row.size, dtype=bool)
        hidden[sensors] = False
        row[hidden] = np.nan  # a NaN reading is skipped: that sensor is absent
        q, w, p = (np.asarray(x) for x in run(q, w, p, row, sun, nadir))
        error = np.concatenate((_qlog(_qmul(truth[k], _qinv(q))), w_true - w))
        history.append(
            (
                np.degrees(np.linalg.norm(error[:3])),
                float(error @ np.linalg.solve(p, error)),
                *_direction_error(q, p, truth[k], sun),
            )
        )
    return np.array(history), (q, w, p)


def _first_tick_below(history: np.ndarray, column: int, limit: float) -> int:
    below = np.nonzero(history[:, column] < limit)[0]
    return int(below[0]) + 1 if below.size else 10**6


def test_cross_terms_complete_the_second_order_spread_of_the_sigma_points() -> None:
    """Numpy only: which part of ``(1/2) tr(H P H P)`` the unscented transform holds.

    For ``z = (1/2) e^T H e`` and a Gaussian ``e`` with covariance ``P = C C^T``
    the variance is ``(1/2) tr(H P H P) = (1/2) sum_ij M_ij^2``, ``M = C^T H C``.
    The 2n + 1 sigma points (alpha = 1, beta = 2, kappa = 0, so gamma^2 = n)
    give ``(n / 4) sum_i M_ii^2 + (1/4) tr(M)^2``: the diagonal terms, weighted
    at least as much as the Gaussian 1/2, and no off-diagonal term. Adding
    ``sum_{i<j} M_ij^2`` therefore covers the Gaussian value without counting
    any part twice.
    """
    rng = np.random.default_rng(5)
    n = 6
    for _ in range(20):
        a = rng.normal(size=(n, n))
        p = a @ a.T + np.eye(n)
        h = rng.normal(size=(n, n))
        h = h + h.T
        c = np.linalg.cholesky(p)
        m = c.T @ h @ c
        gaussian = 0.5 * np.trace(h @ p @ h @ p)

        points = [np.zeros(n)]
        points += [sign * np.sqrt(n) * c[:, i] for sign in (1.0, -1.0) for i in range(n)]
        z = np.array([0.5 * x @ h @ x for x in points])
        w_m = np.full(2 * n + 1, 0.5 / n)
        w_m[0] = 0.0
        w_c = w_m.copy()
        w_c[0] = 2.0
        unscented = float(w_c @ (z - w_m @ z) ** 2)
        np.testing.assert_allclose(
            unscented, 0.25 * n * np.sum(np.diag(m) ** 2) + 0.25 * np.trace(m) ** 2, rtol=1e-12
        )

        cross = float(np.sum(np.triu(m, 1) ** 2))
        np.testing.assert_allclose(cross, gaussian - 0.5 * np.sum(np.diag(m) ** 2), rtol=1e-12)
        assert unscented + cross >= gaussian

        # The four-point second difference half-way between sigma points is n M_ij.
        i, j = 1, 4
        u, v = points[1 + i], points[1 + j]
        corners = [0.5 * (su * u + sv * v) for su in (1.0, -1.0) for sv in (1.0, -1.0)]
        values = [0.5 * x @ h @ x for x in corners]
        np.testing.assert_allclose(
            values[0] - values[1] - values[2] + values[3], n * m[i, j], rtol=1e-10
        )


@pytest.mark.parametrize("kind", FILTERS)
@pytest.mark.parametrize("backend", BACKENDS)
def test_underweighted_fine_sensor_update_matches_numpy_reference(backend: str, kind: str) -> None:
    """One tick, fine Sun + fine Earth sensor, prior sigma 0.5 rad."""
    sigma = 0.5
    run = _package_step(backend, kind, with_gyro=False, underweighting=True)
    plain = _package_step(backend, kind, with_gyro=False)
    for seed in range(6):
        q, w, p, _, _, readings, sun, nadir = _scenario(seed, sigma, 1)
        added: list[float] = []
        q_ref, w_ref, p_ref = _reference_step(
            q, w, p, ("fss", "fes"), [readings[0, 3:5], readings[0, 5:7]], sun, nadir,
            underweighting=True, added=added,
        )
        # The case is meaningful: the added term is far above the sensor noise ...
        assert len(added) == 2 and min(added) > 10.0
        q1, w1, p1 = run(q, w, p, readings[0], sun, nadir)
        assert _angle(q1, q_ref) < 1e-9
        np.testing.assert_allclose(w1, w_ref, atol=1e-9)
        np.testing.assert_allclose(p1, p_ref, atol=1e-8 * np.abs(p_ref).max())
        # ... and the result is not the plain update.
        assert _angle(plain(q, w, p, readings[0], sun, nadir)[0], q_ref) > 1e-5


@pytest.mark.parametrize("kind", FILTERS)
@pytest.mark.parametrize("backend", BACKENDS)
def test_tight_prior_tracking_changes_little(backend: str, kind: str) -> None:
    """Gyro + fine Sun + fine Earth from a 0.02 rad prior, 40 ticks.

    The added term scales with the fourth power of the attitude uncertainty. At
    0.02 rad it is still comparable with the 1 mrad sensor noise for the first
    ticks; once the filter has converged it is about 1e-8 of the noise.
    """
    sigma, ticks = 0.02, 40
    on = _package_step(backend, kind, with_gyro=True, underweighting=True)
    off = _package_step(backend, kind, with_gyro=True)
    for seed in range(5):
        scenario = _scenario(seed, sigma, ticks)
        _, state_on = _run(on, scenario, ticks)
        _, state_off = _run(off, scenario, ticks)
        # Measured: 2e-7 rad and 3e-3 of the largest covariance entry at most.
        assert _angle(state_on[0], state_off[0]) < 1e-6
        assert np.abs(state_on[2] - state_off[2]).max() < 1e-2 * np.abs(state_off[2]).max()


@pytest.mark.parametrize("kind", FILTERS)
@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("off_boresight", (False, True), ids=("near", "off_boresight"))
def test_two_sensor_acquisition_from_one_radian_is_quick_and_consistent(
    backend: str, kind: str, off_boresight: bool
) -> None:
    """20 seeds, gyro + fine Sun + fine Earth, prior sigma 1 rad, 60 ticks (300 off boresight).

    Fully observable, so the total attitude error and the 6-state NEES apply.
    """
    sigma, check = 1.0, 30
    ticks = 300 if off_boresight else 60
    on = _package_step(backend, kind, with_gyro=True, underweighting=True)
    acquired, nees = [], []
    for seed in range(SEEDS):
        scenario = _scenario(seed, sigma, 300 if off_boresight else ticks, off_boresight)
        history, _ = _run(on, scenario, ticks)
        acquired.append(_first_tick_below(history, 0, 1.0))
        nees.append(history[check - 1, 1])
    above = int(np.sum(np.array(nees) > CHI2_6_99))
    if off_boresight:
        # Measured: 17 runs below 1 deg within 6 ticks, and three after 16, 46 and
        # 214 ticks; two of those are above the 99% bound at tick 30. A first update
        # of 90 deg or more from a 1 rad prior leaves the covariance too small
        # whichever reset is used (see the seed 58 tests below); the three slow runs
        # are that tail, and each of them does recover.
        assert sorted(acquired)[-4] <= 8
        assert sorted(acquired)[-2] <= 60
        assert max(acquired) <= 260
        assert above <= 2
    else:
        # Measured: every run below 1 deg within 5 ticks, none above the bound.
        assert max(acquired) <= 8
        assert above == 0
    assert 2.0 < np.median(nees) < 9.0  # 5.3 is nominal


@pytest.mark.parametrize("kind", FILTERS)
@pytest.mark.parametrize("backend", BACKENDS)
def test_acquisition_without_underweighting_from_one_radian_off_boresight(
    backend: str, kind: str
) -> None:
    """The same 20 off-boresight runs with ``fine_sensor_underweighting=False``.

    Measured: 17 runs below 1 deg within 5 ticks, the others after 57, 88 and 254
    ticks; four runs above the 99% bound at tick 30. This is the tail a 1 rad
    prior has without underweighting: it is asserted so that it cannot grow
    unnoticed, not because it is good.
    """
    plain = _package_step(backend, kind, with_gyro=True)
    acquired, nees = [], []
    for seed in range(SEEDS):
        history, _ = _run(plain, _scenario(seed, 1.0, 300, True), 300)
        acquired.append(_first_tick_below(history, 0, 1.0))
        nees.append(history[29, 1])
    assert sorted(acquired)[-4] <= 8
    assert sorted(acquired)[-2] <= 100
    assert max(acquired) <= 300  # every run recovers within the 300 ticks
    assert int(np.sum(np.array(nees) > CHI2_6_99)) <= 4
    assert 2.0 < np.median(nees) < 9.0


@pytest.mark.parametrize("kind", FILTERS)
@pytest.mark.parametrize("backend", BACKENDS)
def test_run_that_starts_160_deg_off_acquires_quickly_with_underweighting(
    backend: str, kind: str
) -> None:
    """Seed 58 off boresight: the initial error is 160 deg under a 1 rad prior.

    The numpy test below shows where the overconfidence of this run comes from.

    With the switch on the run is below 1 deg after 4 ticks, with 0.096 deg and a
    NEES of 12.2 at tick 30. With the switch off it needs 105 ticks (39.7 deg
    and a NEES of 6e6 at tick 30) and is at 0.13 deg after 150: slow, but it
    recovers. Underweighting (the default), or an initial attitude from QUEST or
    TRIAD, is the supported way to start from a prior this wide.
    """
    scenario = _scenario(58, 1.0, 300, True)
    on = _package_step(backend, kind, with_gyro=True, underweighting=True)
    history, _ = _run(on, scenario, 150)
    assert _first_tick_below(history, 0, 1.0) <= 20
    assert history[29, 0] < 1.0
    assert history[29, 1] < CHI2_6_99

    plain = _package_step(backend, kind, with_gyro=True)
    history, _ = _run(plain, scenario, 150)
    assert _first_tick_below(history, 0, 1.0) <= 130
    # Bound the transient as well as eventual recovery. Faster acquisition
    # or a less overconfident update should still pass.
    assert history[29, 0] < 41.0
    assert 0.0 <= history[29, 1] < 6.5e6
    assert np.max(history[129:, 0]) < 1.0
    assert history[-1, 0] < 0.5


@pytest.mark.parametrize("kind", FILTERS)
@pytest.mark.parametrize("backend", BACKENDS)
def test_default_setting_acquires_the_160_deg_run_quickly(backend: str, kind: str) -> None:
    """Seed 58 off boresight with every setting at its default.

    The sequential UKF and SRUKF underweight fine-sensor updates by default, in
    the estimator classes and in the standalone step functions alike. The NEES
    bound is the 99% point of chi-square with 6 dof. Without underweighting the
    run first gets below 1 deg at tick 105; ``fine_sensor_underweighting=False``
    must still give that slow acquisition.
    """
    base = import_module(
        f"GenADCS.backends.{backend}.hardware.ADCS_subsystem.estimator.attitude_estimator"
    )
    cls = getattr(base, "AttitudeSequentialUKF" if kind == "ukf" else "AttitudeSequentialSRUKF")
    args = (IDENTITY, np.zeros(3), np.eye(6) * 0.1, 1e-5)
    assert cls(*args).fine_sensor_underweighting is True
    assert cls(*args, fine_sensor_underweighting=False).fine_sensor_underweighting is False

    scenario = _scenario(58, 1.0, 300, True)
    default = _package_step(backend, kind, with_gyro=True, underweighting=None)
    history, _ = _run(default, scenario, 30)
    assert _first_tick_below(history, 0, 1.0) <= 20
    assert history[29, 0] < 1.0
    assert history[29, 1] < CHI2_6_99

    plain = _package_step(backend, kind, with_gyro=True, underweighting=False)
    history, _ = _run(plain, scenario, 30)
    assert _first_tick_below(history, 0, 1.0) > 30
    assert history[29, 0] > 10.0
    assert history[29, 1] > 1e3 * CHI2_6_99


def test_wide_prior_update_is_overconfident_before_any_reset() -> None:
    """Numpy only, seed 58 off boresight, first tick, fine Sun sensor.

    The correction is 87 deg. The squared Mahalanobis distance of the true
    error is 12.4 in the prior and 35.7 in the updated covariance *before* a
    reset is applied: the measurement update of a prior this wide is already
    overconfident, whichever reset follows. The first-order reset
    ``I + [d x] / 2`` then enlarges the covariance (distance 14.5), which hid
    part of it; the exact reset gives 21.1.
    """
    q, w, p, truth, w_true, readings, sun, nadir = _scenario(58, 1.0, 300, True)
    raw: list[tuple] = []
    q1, w1, p1 = _reference_step(
        q, w, p, ("gyro", "fss"), [readings[0, 0:3], readings[0, 3:5]], sun, nadir, raw=raw
    )
    name, q_before, w_before, p_before, delta, p_raw = raw[-1]
    assert name == "fss"
    error = np.concatenate((_qlog(_qmul(truth[0], _qinv(q_before))), w_true - w_before))
    np.testing.assert_allclose(np.degrees(np.linalg.norm(delta[:3])), 87.41, atol=0.01)
    np.testing.assert_allclose(error @ np.linalg.solve(p_before, error), 12.44, atol=0.01)
    left = error - delta
    np.testing.assert_allclose(left @ np.linalg.solve(p_raw, left), 35.66, atol=0.01)

    after = np.concatenate((_qlog(_qmul(truth[0], _qinv(q1))), w_true - w1))
    np.testing.assert_allclose(after @ np.linalg.solve(p1, after), 21.11, atol=0.01)
    d = delta[:3]
    first_order = np.eye(6)
    first_order[:3, :3] += 0.5 * np.array(
        [[0.0, -d[2], d[1]], [d[2], 0.0, -d[0]], [-d[1], d[0], 0.0]]
    )
    p_first = first_order @ p_raw @ first_order.T
    np.testing.assert_allclose(after @ np.linalg.solve(p_first, after), 14.51, atol=0.01)


@pytest.mark.parametrize("kind", FILTERS)
@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("sigma", (0.5, 1.0))
def test_single_fine_sun_sensor_finds_the_sun_direction(
    backend: str, kind: str, sigma: float
) -> None:
    """20 seeds, gyro + fine Sun sensor only, 60 ticks, judged on the Sun direction.

    The rotation about the Sun line is not observable with one direction
    sensor, so the total attitude error and the 6-state NEES are not used.
    """
    ticks = 60
    on = _package_step(backend, kind, with_gyro=True, underweighting=True)
    acquired, final, nees_early, nees_final = [], [], [], []
    for seed in range(SEEDS):
        scenario = _scenario(seed, sigma, 300)
        history, _ = _run(on, scenario, ticks, GYRO_AND_SUN)
        acquired.append(_first_tick_below(history, 2, 0.1))
        final.append(history[-1, 2])
        nees_early.append(history[9, 3])
        nees_final.append(history[-1, 3])
    # The Sun direction is found quickly and to sensor accuracy (1 mrad noise) ...
    assert max(acquired) <= 20
    assert max(final) < 0.1
    # ... and its covariance is consistent: at most one run above the 99% bound,
    # also at tick 10, while the filter is still converging.
    assert int(np.sum(np.array(nees_early) > CHI2_2_99)) <= 1
    assert int(np.sum(np.array(nees_final) > CHI2_2_99)) <= 1
    assert np.mean(nees_final) < 4.0  # 2 is nominal
